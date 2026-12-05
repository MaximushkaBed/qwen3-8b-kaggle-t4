"""CPU-only checks: kernel model vs reference, ABI, guards, fallback, build."""

from __future__ import annotations

import ctypes
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qwen_t4_tensor_attention import build, dispatch, reference, runtime, testing  # noqa: E402
import kernel_model  # noqa: E402


def _np(t):
    return t.cpu().numpy()


@pytest.mark.parametrize("layout", ["hnd", "nhd"])
@pytest.mark.parametrize("token_groups", [1, 2])
def test_lane_model_matches_reference(layout, token_groups):
    case = testing.make_paged_case(testing.MODEL_CASE, num_kv_heads=2, block_size=16,
                                   layout=layout, seed=token_groups)
    ref = reference.paged_causal_reference(case["q"], case["k"], case["v"],
                                           case["cu_seqlens_q"], case["seqused_k"],
                                           case["block_table"], case["softmax_scale"])
    got = kernel_model.run_model(_np(case["q"]), _np(case["k"]), _np(case["v"]),
                                 case["cu_seqlens_q"].tolist(), case["seqused_k"].tolist(),
                                 _np(case["block_table"]), case["softmax_scale"],
                                 token_groups=token_groups, block_n=32)
    assert not np.isnan(got).any(), "unwritten or NaN-poisoned output"
    err = np.abs(got.astype(np.float32) - ref.numpy())
    assert err.max() < 4e-3, err.max()


def test_reference_honours_causal_offset():
    # A query at local index i must see exactly keys 0..prefix+i: perturbing
    # the first invisible key must not change its output.
    case = testing.make_paged_case([(4, 20)], num_kv_heads=1, block_size=16)
    args = [case[n] for n in ("q", "k", "v", "cu_seqlens_q", "seqused_k", "block_table")]
    base = reference.paged_causal_reference(*args, case["softmax_scale"])
    blk = int(case["block_table"][0, 1])
    case["k"][blk, 1] += 5  # key 17: invisible to row 0 (pos 16), visible to row 1
    moved = reference.paged_causal_reference(*args, case["softmax_scale"])
    assert torch.equal(base[0], moved[0])
    assert not torch.equal(base[1], moved[1])


def test_params_abi():
    assert ctypes.sizeof(runtime.Params) == 168
    assert runtime.Params.q_stride_t.offset == 56
    assert runtime.Params.num_seqs.offset == 144
    assert runtime.Params.scale_log2.offset == 160
    src = build.SOURCE.read_text()
    fields = [n for n, _ in runtime.Params._fields_]
    body = src[src.index("struct Params {"):src.index("};", src.index("struct Params {"))]
    order = [n for n in fields if n in body]
    assert order == fields
    positions = [body.index(" " + n) for n in fields]
    assert positions == sorted(positions), "ctypes field order differs from kernel.cu"


def _kwargs(**over):
    case = testing.make_paged_case([(80, 100), (1, 30)], num_kv_heads=2)
    kw = testing.stock_kwargs(case)
    kw.update(over)
    return kw


@pytest.mark.parametrize("over,reason", [
    ({"softcap": 30.0}, "feature:softcap"),
    ({"window_size": (127, 127)}, "feature:window_size"),
    ({"sinks": torch.zeros(8)}, "feature:sinks"),
    ({"alibi_slopes": torch.zeros(8)}, "feature:alibi_slopes"),
    ({"causal": False}, "feature:causal"),
    ({"causal": torch.ones(2, dtype=torch.bool)}, "feature:causal"),
    ({"kv_quant_mode": 1}, "feature:kv_quant_mode"),
    ({"output_scale": torch.ones(())}, "feature:output_scale"),
    ({"chunk_lookback": 2}, "feature:chunk_lookback"),
    ({"use_td": True}, "feature:use_td"),
    ({"brand_new_flag": 1}, "unknown_arg:brand_new_flag"),
    ({"max_seqlen_q": 64}, "short_query"),
    ({}, "not_cuda"),
])
def test_call_reason(over, reason):
    assert dispatch.call_reason((), _kwargs(**over)) == reason


def test_positional_and_missing():
    kw = _kwargs()
    assert dispatch.call_reason((kw.pop("q"),), kw) == "positional_args"
    kw = _kwargs()
    del kw["block_table"]
    assert dispatch.call_reason((), kw) == "missing:block_table"


def test_wrapper_falls_back_with_identical_arguments():
    calls = []

    def stock(*args, **kwargs):
        calls.append((args, kwargs))
        return "stock-result"

    wrapper = dispatch.make_wrapper(stock)
    kw = _kwargs(softcap=50.0)
    before = kw["out"].clone()
    dispatch.COUNTS.clear()
    assert wrapper(**kw) == "stock-result"
    (args, got), = calls
    assert args == () and got.keys() == kw.keys()
    assert all(got[n] is kw[n] for n in kw)
    assert torch.equal(kw["out"].isnan(), before.isnan())  # untouched
    assert dispatch.COUNTS == {"stock:feature:softcap": 1}


def test_wrapper_follows_rebound_ops_function():
    seen = []
    newer = lambda *a, **k: seen.append("newer")  # noqa: E731
    wrapper = dispatch.make_wrapper(lambda *a, **k: seen.append("old"), lambda: newer)
    wrapper(**_kwargs(softcap=1.0))
    assert seen == ["newer"]


def test_install_wraps_backend_name_only(monkeypatch):
    import types

    def original(**kw):
        return "orig"

    ops = types.ModuleType(dispatch.OPS_MODULE)
    ops.unified_attention = original
    backend = types.ModuleType(dispatch.BACKEND_MODULE)
    backend.unified_attention = original
    monkeypatch.setitem(sys.modules, dispatch.OPS_MODULE, ops)
    monkeypatch.setitem(sys.modules, dispatch.BACKEND_MODULE, backend)
    assert dispatch.install() and dispatch.install()  # idempotent
    assert getattr(backend.unified_attention, dispatch.MARKER)
    assert backend.unified_attention.__wrapped__ is original
    assert ops.unified_attention is original
    assert backend.unified_attention(**_kwargs()) == "orig"  # CPU -> stock
    dispatch.uninstall()
    assert backend.unified_attention is original


def test_manifest_matches_source_and_cubins():
    manifest = json.loads(build.MANIFEST.read_text())
    assert manifest["source_sha256"] == build.source_sha256()
    assert manifest["arch"] == "sm_75"
    assert set(manifest["variants"]) == set(build.VARIANTS)
    for name, entry in manifest["variants"].items():
        blob = build.cubin_path(name).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == entry["cubin_sha256"]
        assert entry["ptxas"]["spill_stores"] == 0 and entry["ptxas"]["spill_loads"] == 0
        if entry["sass"] is not None:
            n_tiles = entry["macros"]["BLOCK_N"] // 8
            # QK^T: n_tiles x 16 k-steps; PV: n_tiles x 16 dim tiles, per KV tile.
            assert entry["sass"].get("HMMA.1688.F32") == 2 * n_tiles * 16
            assert entry["sass"].get("LDSM.16.M88.4", 0) > 0
            assert entry["sass"].get("LDSM.16.MT88.4", 0) > 0


def test_build_is_reproducible():
    try:
        lib = build.load_nvrtc()[0]
    except RuntimeError:
        pytest.skip("NVRTC not available")
    manifest = json.loads(build.MANIFEST.read_text())
    if manifest["nvrtc_version"] != build.nvrtc_version(lib):
        pytest.skip("different NVRTC version than the one recorded")
    cubin, _ = build.compile_variant(build.DEFAULT_VARIANT, lib)
    assert cubin == build.cubin_path(build.DEFAULT_VARIANT).read_bytes()


def test_short_decode_selects_measured_shapes_only():
    from types import SimpleNamespace

    def kwargs(batch, tokens):
        return dict(max_seqlen_q=tokens, seqused_k=SimpleNamespace(shape=(batch,)), q=SimpleNamespace(shape=(batch*tokens, 16, 128)),
                    k=SimpleNamespace(shape=(100, 64, 4, 128)))

    for batch, query, expected in [(1, 1, False), (7, 4, False), (8, 1, True), (32, 4, True),
                                   (64, 4, True), (65, 4, False), (32, 16, False)]:
        kw = kwargs(batch, query)
        assert dispatch.short_decode_shape(kw) is expected
        kw["k"] = SimpleNamespace(shape=(100, 16, 4, 128))
        assert not dispatch.short_decode_shape(kw)
        kw["q"] = SimpleNamespace(shape=(batch * query, 32, 128))
        kw["k"] = SimpleNamespace(shape=(100, 64, 8, 128))
        assert dispatch.short_decode_shape(kw, replica=True) is expected
        assert not dispatch.short_decode_shape(kw)
