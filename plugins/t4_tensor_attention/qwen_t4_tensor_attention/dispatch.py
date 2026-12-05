"""Guards, direct API and the optional ``unified_attention`` wrapper.

The wrapper replaces the name ``unified_attention`` inside
``vllm.v1.attention.backends.triton_attn`` only (the TRITON_ATTN call site).
A call is *qualified* only when every argument is understood and has the
neutral value for plain dense causal FP16 attention; anything else, including
an unknown new keyword, positional arguments, unsupported graph captures, or a kernel
load/launch error, goes to the stock function with the original arguments.
The kernel never writes ``out`` for an unqualified call.
"""

from __future__ import annotations

import collections
import importlib
import json
import logging
import os
import threading

from . import build

logger = logging.getLogger("vllm.qwen_t4_tensor_attention")

OPS_MODULE = "vllm.v1.attention.ops.triton_unified_attention"
BACKEND_MODULE = "vllm.v1.attention.backends.triton_attn"
MARKER = "_qwen_t4_tensor_attention"

HEAD_SIZE = 128
QUERIES_PER_KV = 4
DEFAULT_MIN_QUERY_LEN = 65  # same band edge the stock 2D path uses for prefill

COUNTS: collections.Counter[str] = collections.Counter()

# Keywords the stock TRITON_ATTN backend passes (vLLM v0.34.0). For each one
# that the kernel does not consume, the predicate says when the value is
# neutral for dense causal FP16 attention.
_NONE = lambda x: x is None  # noqa: E731
NEUTRAL = {
    "alibi_slopes": _NONE,
    "use_alibi_sqrt": lambda x: x is False or x == 0,
    "qq_bias": _NONE,
    "sinks": _NONE,
    "output_scale": _NONE,
    "mm_prefix_range": _NONE,
    "rswa_prefix_lens": _NONE,
    "rswa_window": _NONE,
    "k_scale_cache": _NONE,
    "v_scale_cache": _NONE,
    "q_descale": _NONE,
    "chunk_lookback": lambda x: x == -1,
    "use_td": lambda x: x is False or x == 0,
    "softcap": lambda x: x is None or x == 0,
    "window_size": lambda x: x is None or tuple(x) == (-1, -1),
    "kv_quant_mode": lambda x: int(x) == 0,  # KVQuantMode.NONE
    "causal": lambda x: x is True,  # bool only; per-seq tensors are rejected
    # Only meaningful with mm_prefix_range, which must be None.
    "mm_prefix_clamp_sliding_window": lambda x: True,
    # The stock kernel reads per-tensor descales only in FP8 mode
    # (KV_QUANT_MODE == 1); in NONE mode they are ignored.
    "k_descale": lambda x: True,
    "v_descale": lambda x: True,
    # Split-KV (3D) scratch: only changes how stock splits work, never the math.
    "seq_threshold_3D": lambda x: True,
    "num_par_softmax_segments": lambda x: True,
    "softmax_segm_output": lambda x: True,
    "softmax_segm_max": lambda x: True,
    "softmax_segm_expsum": lambda x: True,
    # Host-side bound; the kernel derives everything from seqused_k.
    "max_seqlen_k": lambda x: True,
}
CONSUMED = ("q", "k", "v", "out", "cu_seqlens_q", "max_seqlen_q", "seqused_k",
            "softmax_scale", "block_table")
REQUIRED = CONSUMED + ("causal",)

_cap_cache: dict[int, tuple[int, int]] = {}
_disabled: dict[int, str] = {}
_cfg_lock = threading.Lock()


def min_query_len() -> int:
    return int(os.environ.get("QWEN_T4_TENSOR_ATTN_MIN_QUERY", DEFAULT_MIN_QUERY_LEN))


def variant() -> str:
    name = os.environ.get("QWEN_T4_TENSOR_ATTN_VARIANT", build.DEFAULT_VARIANT)
    return name if name in build.VARIANTS else build.DEFAULT_VARIANT


def _capability(torch, index: int) -> tuple[int, int]:
    cap = _cap_cache.get(index)
    if cap is None:
        with _cfg_lock:
            cap = _cap_cache.setdefault(index, torch.cuda.get_device_capability(index))
    return cap


def tensor_reason(q, k, v, out, cu_seqlens_q, seqused_k, block_table) -> str | None:
    """None if the tensors fit the kernel contract, else a short reason."""
    import torch

    f16, i32 = torch.float16, torch.int32
    if not all(isinstance(t, torch.Tensor) for t in (q, k, v, out, cu_seqlens_q,
                                                     seqused_k, block_table)):
        return "non_tensor"
    if q.device.type != "cuda" or torch.version.hip is not None:
        return "not_cuda"
    dev = q.device
    if any(t.device != dev for t in (k, v, out, cu_seqlens_q, seqused_k, block_table)):
        return "mixed_devices"
    if not (q.dtype == k.dtype == v.dtype == out.dtype == f16):
        return "dtype"
    if q.dim() != 3 or k.dim() != 4 or v.dim() != 4 or out.shape != q.shape:
        return "rank_or_shape"
    if q.shape[2] != HEAD_SIZE or k.shape[3] != HEAD_SIZE or v.shape != k.shape:
        return "head_size"
    if k.shape[2] == 0 or q.shape[1] not in (4 * k.shape[2], 8 * k.shape[2]):
        return "gqa_ratio"
    if q.shape[0] == 0:
        return "empty"
    if not (cu_seqlens_q.dtype == seqused_k.dtype == block_table.dtype == i32):
        return "index_dtype"
    if (cu_seqlens_q.dim() != 1 or seqused_k.dim() != 1 or block_table.dim() != 2
            or cu_seqlens_q.shape[0] != seqused_k.shape[0] + 1
            or block_table.shape[0] < seqused_k.shape[0] or seqused_k.shape[0] == 0):
        return "index_shape"
    if (cu_seqlens_q.stride(0) != 1 or seqused_k.stride(0) != 1
            or block_table.stride(1) != 1):
        return "index_stride"
    # Q/out: 4-byte half2 accesses; K/V: 16-byte row chunks.
    if any(t.stride(2) != 1 for t in (q, out)) or any(t.stride(3) != 1 for t in (k, v)):
        return "inner_stride"
    if any(s % 2 for t in (q, out) for s in t.stride()[:2]) or any(
            t.data_ptr() % 4 for t in (q, out)):
        return "qo_alignment"
    if any(s % 8 for t in (k, v) for s in t.stride()[:3]) or any(
            t.data_ptr() % 16 for t in (k, v)):
        return "kv_alignment"
    if _capability(torch, dev.index if dev.index is not None else
                   torch.cuda.current_device()) != (7, 5):
        return "not_sm75"
    return None


def short_decode_shape(kwargs, replica=False):
    """Select grouped short-query shapes for a TP rank or an unsharded worker."""
    kv_heads = 8 if replica else 4
    return (kwargs.get("max_seqlen_q") in (1, 4)
            and 8 <= kwargs["seqused_k"].shape[0] <= 64
            and kwargs["q"].shape[1:] == (4 * kv_heads, HEAD_SIZE)
            and kwargs["k"].shape[1:3] == (64, kv_heads))


def call_reason(args, kwargs, short_decode=False) -> str | None:
    """None if this ``unified_attention`` call is qualified, else a reason."""
    if args:
        return "positional_args"
    for name in REQUIRED:
        if name not in kwargs:
            return "missing:" + name
    for name, value in kwargs.items():
        if name in CONSUMED:
            continue
        pred = NEUTRAL.get(name)
        if pred is None:
            return "unknown_arg:" + name
        try:
            if not pred(value):
                return "feature:" + name
        except Exception:
            return "feature:" + name
    msq = kwargs["max_seqlen_q"]
    if not isinstance(msq, int) or (msq < min_query_len() and not short_decode):
        return "short_query"
    if not isinstance(kwargs["softmax_scale"], (int, float)):
        return "scale_type"
    try:
        ops = importlib.import_module(OPS_MODULE)
        if getattr(ops, "is_batch_invariant", False):
            return "batch_invariant"
    except ImportError:
        pass
    reason = tensor_reason(kwargs["q"], kwargs["k"], kwargs["v"], kwargs["out"],
                           kwargs["cu_seqlens_q"], kwargs["seqused_k"], kwargs["block_table"])
    if reason is not None:
        return reason
    import torch

    # In a decode graph, the tensor shapes and launch grid are fixed. The kernel
    # reads the current lengths, query offsets and page table from device memory.
    if not short_decode and torch.cuda.is_current_stream_capturing():
        return "graph_capture"
    return None


def run_kernel(q, k, v, out, cu_seqlens_q, seqused_k, block_table, softmax_scale,
               variant_name: str | None = None) -> None:
    """Launch on the current stream. Caller is responsible for the guards."""
    import torch

    from . import runtime

    index = q.device.index if q.device.index is not None else torch.cuda.current_device()
    kern = runtime.get_kernel(index, variant_name or variant())
    stream = torch.cuda.current_stream(q.device).cuda_stream
    if q.shape[1] == QUERIES_PER_KV * k.shape[2]:
        kern.launch(q, k, v, out, cu_seqlens_q, seqused_k, block_table, softmax_scale, stream)
        return
    for qs, ks, vs, dest in gqa8_views(q, k, v, out):
        kern.launch(qs, ks, vs, dest, cu_seqlens_q, seqused_k, block_table, softmax_scale, stream)


def gqa8_views(q, k, v, out):
    """Expose each physical KV head twice to the four-query-per-KV SM75 binary."""
    for head in range(k.shape[2]):
        query_heads = slice(head * 8, (head + 1) * 8)
        ks = k[:, :, head:head+1].expand(-1, -1, 2, -1)
        vs = v[:, :, head:head+1].expand(-1, -1, 2, -1)
        yield q[:, query_heads], ks, vs, out[:, query_heads]


def paged_prefill(q, k, v, out, cu_seqlens_q, seqused_k, block_table, softmax_scale,
                  variant_name: str | None = None):
    """Direct API with the same tensor contract; raises if unsupported."""
    reason = tensor_reason(q, k, v, out, cu_seqlens_q, seqused_k, block_table)
    if reason is not None:
        raise ValueError(f"t4_tensor_attention does not support this call: {reason}")
    run_kernel(q, k, v, out, cu_seqlens_q, seqused_k, block_table, softmax_scale,
               variant_name)
    return out


def make_wrapper(fallback, resolve_fallback=None):
    """Wrap ``fallback``; ``resolve_fallback()`` may return a newer target."""

    long_counts = collections.Counter()
    observed = 0
    threshold = min_query_len()
    enable_short = os.environ.get("QWEN_T4_SHORT_DECODE") == "1"
    replica = os.environ.get("QWEN_T4_REPLICA_SHORT_DECODE") == "1"
    enable_single = os.environ.get("QWEN_T4_GROUPED_SINGLE") == "1"

    def record(kwargs, decision):
        nonlocal observed
        COUNTS[decision] += 1
        length = kwargs.get("max_seqlen_q")
        if not isinstance(length, int) or length < threshold:
            return
        observed += 1
        long_counts[decision] += 1
        if observed == 1 or observed % 256 == 0:
            logger.info("t4_long_dispatch %s", json.dumps({"pid": os.getpid(), "calls": observed,
                        "outcomes": dict(long_counts)}))

    def unified_attention(*args, **kwargs):
        target = fallback
        if resolve_fallback is not None:
            newer = resolve_fallback()
            if newer is not None and not getattr(newer, MARKER, False):
                target = newer
        try:
            short = enable_short and short_decode_shape(kwargs, replica=replica)
            single = (enable_single and kwargs.get("max_seqlen_q") in (1, 4)
                      and kwargs["seqused_k"].shape[0] == 1 and kwargs["q"].shape[0] <= 4
                      and kwargs["q"].shape[1:] == (16, HEAD_SIZE) and kwargs["k"].shape[1:3] == (64, 4))
            reason = call_reason(args, kwargs, short or single)
        except Exception:  # a guard bug must never break attention
            reason = "guard_error"
        if reason is None:
            q = kwargs["q"]
            index = q.device.index if q.device.index is not None else -1
            if index in _disabled:
                reason = "disabled_after_error"
        if reason is not None:
            record(kwargs, "stock:" + reason)
            return target(*args, **kwargs)
        try:
            if single:
                from .grouped import run_single
                run_single(kwargs["q"], kwargs["k"], kwargs["v"], kwargs["out"], kwargs["cu_seqlens_q"],
                           kwargs["seqused_k"], kwargs["block_table"], kwargs["softmax_scale"])
            else:
                run_kernel(kwargs["q"], kwargs["k"], kwargs["v"], kwargs["out"],
                           kwargs["cu_seqlens_q"], kwargs["seqused_k"], kwargs["block_table"],
                           kwargs["softmax_scale"], "tg1_n32" if short else variant())
        except Exception as exc:  # load/launch failure: nothing was written
            _disabled[index] = repr(exc)
            logger.warning("t4_tensor_attention disabled on cuda:%d: %r", index, exc)
            record(kwargs, "stock:launch_error")
            return target(*args, **kwargs)
        if single:
            COUNTS["grouped_single"] += 1
            if COUNTS["grouped_single"] == 1:
                logger.info("t4_grouped_single: first launch pid=%d", os.getpid())
        if short:
            COUNTS["short_decode"] += 1
            if COUNTS["short_decode"] == 1:
                logger.info("t4_short_decode: first native launch pid=%d", os.getpid())
        record(kwargs, "candidate")
        if COUNTS["candidate"] == 1:
            logger.info("t4_tensor_attention: first candidate launch (variant=%s, "
                        "max_seqlen_q=%d)", "grouped-s8-n64" if single else ("tg1_n32" if short else variant()), kwargs["max_seqlen_q"])
        return None  # stock unified_attention also returns None

    setattr(unified_attention, MARKER, True)
    unified_attention.__wrapped__ = fallback
    return unified_attention


def install() -> bool:
    """Rebind ``triton_attn.unified_attention``. Idempotent; returns success."""
    backend = importlib.import_module(BACKEND_MODULE)
    ops = importlib.import_module(OPS_MODULE)
    current = getattr(backend, "unified_attention", None)
    if current is None:
        logger.warning("t4_tensor_attention: %s has no unified_attention", BACKEND_MODULE)
        return False
    if getattr(current, MARKER, False):
        return True

    ops_at_install = getattr(ops, "unified_attention", None)

    def resolve():
        # If the ops-module function is rebound after us (e.g. another
        # hash-pinned patch that cannot see through this wrapper), fall back to
        # the newer one so it is not bypassed; otherwise use what we wrapped.
        newer = getattr(ops, "unified_attention", None)
        return None if newer is ops_at_install else newer

    backend.unified_attention = make_wrapper(current, resolve)
    logger.info("t4_tensor_attention installed (variant=%s, min_query_len=%d)",
                variant(), min_query_len())
    return True


def uninstall() -> None:
    backend = importlib.import_module(BACKEND_MODULE)
    current = getattr(backend, "unified_attention", None)
    if current is not None and getattr(current, MARKER, False):
        backend.unified_attention = current.__wrapped__
