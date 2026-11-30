"""CPU-only checks for the SM75 prefill tile patch (no vLLM, no GPU needed).

    python -m pytest -q plugins/t4_prefill/tests    # or: python plugins/t4_prefill/tests/test_offline.py

1. Against the pinned upstream file (VLLM_SRC, default /tmp/vllm-src-0340), if present:
   sha256 matches, the AST transform finds its anchor and inserts exactly one statement.
2. On a synthetic stand-in module: install() rebinds references imported before
   and after the patch, the policy tunes only the guarded case, and guard failures
   fall back to the stock launch values.
"""

import hashlib
import importlib
import os
import sys
import tempfile
import textwrap
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from qwen_t4_prefill import patch, policy  # noqa: E402

UPSTREAM = Path(os.environ.get("VLLM_SRC", "/tmp/vllm-src-0340")) / (
    "vllm/v1/attention/ops/triton_unified_attention.py"
)


def test_pinned_upstream_transform():
    if not UPSTREAM.exists():
        print("skip: no upstream source at", UPSTREAM)
        return
    raw = UPSTREAM.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == patch.PINNED_SHA256
    stock, patched, line = patch.transform_source(raw.decode(), str(UPSTREAM), "t")
    assert patch.hook_name("t") in patched.co_names
    assert patch.hook_name("t") not in stock.co_names
    assert stock.co_firstlineno == patched.co_firstlineno
    assert stock.co_varnames == patched.co_varnames
    src_lines = raw.decode().splitlines()
    # the hook sits on the last line of the RDNA tuning block, before grid setup
    assert "TILE_SIZE_PREFILL, launch_num_warps, launch_num_stages = config" in src_lines[line - 1]
    lines = {ln for _, _, ln in patched.co_lines() if ln}
    assert lines <= set(range(stock.co_firstlineno, stock.co_firstlineno + 600))


FAKE_SOURCE = textwrap.dedent(
    '''
    import enum

    class KVQuantMode(enum.IntEnum):
        NONE = 0
        FP8_PER_TENSOR = 1

    is_batch_invariant = False
    is_gfx1201 = is_gfx1100 = False

    def unified_attention(q, k, v, max_seqlen_q, num_seqs, use_3d=False,
                          sliding_window_val=0, kv_quant_mode=KVQuantMode.NONE):
        num_queries_per_kv = q.shape[1] // k.shape[2]
        head_size = head_size_padded = q.shape[2]
        BLOCK_M = 16
        BLOCK_Q = BLOCK_M // num_queries_per_kv
        launch_num_warps = launch_num_stages = None
        tuned_large_head = False
        rdna_prefill_tile = None
        total_num_q_blocks = q.shape[0] // BLOCK_Q + num_seqs
        chunk_lookback = -1
        TILE_SIZE_PREFILL = 32
        use_td = use_alibi_slopes = use_qq_bias = use_per_seq_causal = False
        use_mm_prefix = use_rswa = False
        use_causal = True
        sinks = output_scale = q_descale = None
        softcap = 0
        if (is_gfx1201 or is_gfx1100) and not is_batch_invariant:
            pass
        return (BLOCK_M, BLOCK_Q, TILE_SIZE_PREFILL, launch_num_warps,
                launch_num_stages, total_num_q_blocks)
    '''
)


class FakeTensor:
    def __init__(self, shape, dtype=torch.float16, device="cuda"):
        self.shape = shape
        self.dtype = dtype
        self.device = types.SimpleNamespace(type=device, index=0)


def _fake_module(tmp: Path):
    path = tmp / "fake_tua.py"
    path.write_text(FAKE_SOURCE)
    spec = importlib.util.spec_from_file_location(patch.MODULE, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[patch.MODULE] = mod
    spec.loader.exec_module(mod)
    return mod, hashlib.sha256(path.read_bytes()).hexdigest()


def test_install_rebinds_and_guards():
    saved = {k: sys.modules.get(k) for k in (patch.MODULE, "early_user", "late_user")}
    pinned = patch.PINNED_SHA256
    cap = policy._capability
    try:
        with tempfile.TemporaryDirectory() as d:
            mod, digest = _fake_module(Path(d))
            patch.PINNED_SHA256 = digest
            policy._capability = lambda device: (7, 5)
            orig = mod.unified_attention
            early = types.ModuleType("early_user")
            early.unified_attention = orig  # `from ... import unified_attention` before
            sys.modules["early_user"] = early

            info = patch.install()
            assert "early_user.unified_attention" in info["rebound"]
            assert patch.install()["already_installed"]
            late = types.ModuleType("late_user")
            exec(f"from {patch.MODULE} import unified_attention", late.__dict__)
            sys.modules["late_user"] = late
            fn = mod.unified_attention
            assert fn is early.unified_attention is late.unified_attention
            assert fn is not orig and fn.__wrapped__ is orig

            q, kv = FakeTensor((2048 + 30, 16, 128)), FakeTensor((100, 64, 4, 128))
            stock = orig(q, kv, kv, 2048, 31)
            assert stock == (16, 4, 32, None, None, (2048 + 30) // 4 + 31)
            assert fn(q, kv, kv, 2048, 31) == (64, 16, 32, 4, 1, (2048 + 30) // 16 + 31)
            # every guard failure keeps the stock launch
            assert fn(q, kv, kv, 64, 31) == orig(q, kv, kv, 64, 31)  # short band
            assert fn(q, kv, kv, 2048, 31, use_3d=True) == stock
            assert fn(q, kv, kv, 2048, 31, sliding_window_val=4096) == stock
            assert fn(q, kv, kv, 2048, 31, kv_quant_mode=mod.KVQuantMode.FP8_PER_TENSOR) == stock
            bf = FakeTensor(q.shape, dtype=torch.bfloat16)
            assert fn(bf, kv, kv, 2048, 31) == orig(bf, kv, kv, 2048, 31)
            gqa8 = FakeTensor((2048, 32, 128))
            assert fn(gqa8, kv, kv, 2048, 1) == orig(gqa8, kv, kv, 2048, 1)
            h64 = FakeTensor((2048, 16, 64)), FakeTensor((100, 64, 4, 64))
            assert fn(h64[0], h64[1], h64[1], 2048, 1) == orig(h64[0], h64[1], h64[1], 2048, 1)
            cpu = FakeTensor(q.shape, device="cpu")
            assert fn(cpu, kv, kv, 2048, 31) == stock
            policy._capability = lambda device: (8, 0)
            assert fn(q, kv, kv, 2048, 31) == stock
            mod.is_batch_invariant = True  # module flag stays live in the patched copy
            policy._capability = lambda device: (7, 5)
            assert fn(q, kv, kv, 2048, 31) == stock
            print("counts", dict(policy.COUNTS))
    finally:
        patch.PINNED_SHA256 = pinned
        policy._capability = cap
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_hash_mismatch_refuses():
    saved = sys.modules.get(patch.MODULE)
    try:
        with tempfile.TemporaryDirectory() as d:
            _fake_module(Path(d))
            try:
                patch.install()
            except patch.PatchError as e:
                assert "sha256" in str(e)
            else:
                raise AssertionError("install accepted an unpinned source")
    finally:
        if saved is None:
            sys.modules.pop(patch.MODULE, None)
        else:
            sys.modules[patch.MODULE] = saved


if __name__ == "__main__":
    test_pinned_upstream_transform()
    test_install_rebinds_and_guards()
    test_hash_mismatch_refuses()
    print("ok")
