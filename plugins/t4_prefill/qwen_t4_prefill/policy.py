"""Launch-geometry policy for the SM75 prefill tile experiment.

The hook below is called from inside a hash-pinned copy of upstream
``unified_attention`` right after vLLM's own 2D/3D choice and RDNA tuning, and
before the kernel launch. It returns the six launch values unchanged unless every
guard passes, in which case only the 2D launch geometry changes to
``(BLOCK_M, TILE_SIZE, num_warps, num_stages) = TUNED_2D``. The kernel, its
arguments and every other constexpr stay as upstream computed them.
"""

from __future__ import annotations

import collections
import logging
import threading

# (BLOCK_M, TILE_SIZE, num_warps, num_stages): the gfx1201/gfx1100 65-4095 band
# entry for head 128, used as the SM75 starting point.
TUNED_2D = (64, 32, 4, 1)
# Upstream band boundary: max_seqlen_q <= 64 keeps the default launch (decode,
# EAGLE verification, short chunks).
MIN_PREFILL_QUERY_LEN = 65

logger = logging.getLogger("vllm.qwen_t4_prefill")

# Per-process decision counters, read by the diagnostic script.
COUNTS: collections.Counter[str] = collections.Counter()

_cap_cache: dict[int, tuple[int, int]] = {}
_cap_lock = threading.Lock()


def _capability(device) -> tuple[int, int]:
    index = device.index
    if index is None:
        import torch

        index = torch.cuda.current_device()
    cap = _cap_cache.get(index)
    if cap is None:
        import torch

        with _cap_lock:
            cap = _cap_cache.setdefault(index, torch.cuda.get_device_capability(index))
    return cap


def fallback_reason(
    *,
    config,
    use_3d,
    q,
    k,
    v,
    kv_quant_mode,
    kv_quant_none,
    max_seqlen_q,
    num_seqs,
    num_queries_per_kv,
    head_size,
    head_size_padded,
    sliding_window_val,
    chunk_lookback,
    use_td,
    use_alibi_slopes,
    use_qq_bias,
    sinks,
    softcap,
    use_causal,
    use_per_seq_causal,
    use_mm_prefix,
    use_rswa,
    output_scale,
    q_descale,
    tuned_large_head,
    rdna_prefill_tile,
    is_batch_invariant,
    is_rdna,
):
    """Return None when the tuned 2D launch applies, else a short reason."""
    import torch

    if config is None:
        return "disabled"
    if is_batch_invariant:
        return "batch_invariant"
    if use_3d:
        return "split_kv_3d"
    if max_seqlen_q < MIN_PREFILL_QUERY_LEN:
        return "short_query"
    if is_rdna or tuned_large_head or rdna_prefill_tile is not None:
        return "other_tuning"
    if q.device.type != "cuda" or torch.version.hip is not None:
        return "not_cuda"
    if not (q.dtype == k.dtype == v.dtype == torch.float16):
        return "dtype"
    if kv_quant_mode != kv_quant_none or q_descale is not None:
        return "quantized"
    if output_scale is not None:
        return "fp8_output"
    if head_size != 128 or head_size_padded != 128:
        return "head_size"
    if num_queries_per_kv != 4:
        return "gqa_ratio"
    if sliding_window_val > 0 or chunk_lookback > -1:
        return "sliding_window"
    if use_td:
        return "tensor_descriptor"
    if (
        use_alibi_slopes
        or use_qq_bias
        or sinks is not None
        or softcap > 0
        or not use_causal
        or use_per_seq_causal
        or use_mm_prefix
        or use_rswa
    ):
        return "exotic_masking"
    if _capability(q.device) != (7, 5):
        return "not_sm75"
    return None


def make_hook(config=TUNED_2D):
    """Build the hook injected into the patched function's globals.

    ``config=None`` gives a pass-through hook (used by the diagnostic as an
    in-process control for the patch mechanism itself).
    """

    def hook(current, **guards):
        try:
            reason = fallback_reason(config=config, **guards)
        except Exception:  # never let the experiment break attention
            reason = "hook_error"
        if reason is not None:
            COUNTS["stock:" + reason] += 1
            return current
        block_m, tile, warps, stages = config
        num_queries_per_kv = guards["num_queries_per_kv"]
        block_q = block_m // num_queries_per_kv
        q = guards["q"]
        num_seqs = guards["num_seqs"]
        COUNTS["tuned"] += 1
        if COUNTS["tuned"] == 1:
            logger.info(
                "SM75 prefill tile: first tuned 2D launch (BLOCK_M, TILE, warps, "
                "stages)=%s, max_seqlen_q=%d", config, guards["max_seqlen_q"]
            )
        # Same upper bound upstream uses: floor(T / BLOCK_Q) + num_seqs.
        return block_m, block_q, tile, warps, stages, q.shape[0] // block_q + num_seqs

    hook.config = config
    return hook
