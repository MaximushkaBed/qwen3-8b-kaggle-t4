#!/usr/bin/env python3
"""Correctness + CUDA-event timing: stock vLLM unified_attention vs the SM75
tensor-core candidate (plugins/t4_tensor_attention), both against an
independent FP32 reference, on stock-layout paged FP16 KV caches.

    python scripts/bench_t4_tensor_attention.py --out /kaggle/working/t4ta.json

Cases (testing.CASES): paged mixed small/long batch with decode rows, chunked
prefill with large causal q offsets, a deep long-document chunk, and a long
prefill. Physical KV blocks are shuffled, block-table padding points at a NaN
block, every cache slot and output starts as NaN, q is a strided qkv view.

Nothing here installs the plugin globally. ``--check-dispatch`` exercises the
wrapper in-process: a qualified call must equal the direct candidate bit for
bit, an unqualified call must equal stock bit for bit.

Timings are what this run measured on this GPU (median of per-iteration CUDA
events after warm-up, L2 not flushed); "derived TFLOP/s" only divides the
causal FLOP count by those times. They are not a hardware-speed claim.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plugins" / "t4_tensor_attention"))

from qwen_t4_tensor_attention import build, dispatch, reference, testing  # noqa: E402


def time_cuda(fn, warmup: int, iters: int) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return {"median_ms": statistics.median(times), "min_ms": times[0],
            "p90_ms": times[min(len(times) - 1, int(0.9 * len(times)))], "iters": iters}


def errors(out, ref) -> dict:
    o = out.float()
    nan = int(torch.isnan(o).sum())
    d = (o - ref).abs()
    d = torch.nan_to_num(d, nan=float("inf"))
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "nan": nan}


def stock_function():
    try:
        from vllm.v1.attention.ops import triton_unified_attention as ops
    except Exception as exc:  # vLLM absent or failing to import
        return None, f"{type(exc).__name__}: {exc}"
    return ops.unified_attention, None


def stock_mma_report() -> dict:
    """Count MMA instructions in whatever stock Triton kernels were compiled."""
    try:
        from vllm.v1.attention.ops import triton_unified_attention as ops

        jit = ops.kernel_unified_attention
        found = []
        for dev_cache in getattr(jit, "device_caches", {}).values():
            kernels = dev_cache[0] if isinstance(dev_cache, tuple) else dev_cache
            for compiled in kernels.values():
                asm = getattr(compiled, "asm", {})
                ptx = asm.get("ptx", "")
                entry = {"ptx_mma_sync": ptx.count("mma.sync"),
                         "ptx_lines": ptx.count("\n")}
                try:
                    sass = asm["sass"]
                    entry["sass_HMMA"] = sass.count("HMMA")
                except Exception:
                    entry["sass_HMMA"] = None
                found.append(entry)
        return {"kernels": found}
    except Exception as exc:
        return {"error": repr(exc)}


def run_case(name, specs, layout, kv_heads, block_size, variants, stock, args) -> dict:
    case = testing.make_paged_case(specs, num_kv_heads=kv_heads, block_size=block_size,
                                   layout=layout, device="cuda", seed=args.seed)
    ref = reference.paged_causal_reference(
        case["q"], case["k"], case["v"], case["cu_seqlens_q"], case["seqused_k"],
        case["block_table"], case["softmax_scale"])
    flops = testing.causal_flops(specs, case["q"].shape[1])
    row = {"case": name, "layout": layout, "specs": specs, "num_kv_heads": kv_heads,
           "block_size": block_size, "tokens": int(case["q"].shape[0]),
           "k_strides": list(case["k"].stride()), "q_strides": list(case["q"].stride()),
           "causal_gflop": flops / 1e9, "results": {}}
    outs = {}

    if stock is not None:
        out = torch.full_like(case["out"], float("nan"))
        kw = testing.stock_kwargs(case, out)
        stock(**kw)
        torch.cuda.synchronize()
        res = errors(out, ref)
        res.update(time_cuda(lambda: stock(**kw), args.warmup, args.iters))
        outs["stock"] = out
        row["results"]["stock"] = res

    cap = torch.cuda.get_device_capability()
    for var in variants:
        if cap != (7, 5):
            row["results"][var] = {"skipped": f"cubin is sm_75, device is sm_{cap[0]}{cap[1]}"}
            continue
        out = torch.full_like(case["out"], float("nan"))
        call = (lambda o=out, v=var: dispatch.paged_prefill(
            case["q"], case["k"], case["v"], o, case["cu_seqlens_q"], case["seqused_k"],
            case["block_table"], case["softmax_scale"], variant_name=v))
        call()
        torch.cuda.synchronize()
        res = errors(out, ref)
        if "stock" in outs:
            res["max_abs_vs_stock"] = float((out.float() - outs["stock"].float()).abs().max())
        res.update(time_cuda(call, args.warmup, args.iters))
        outs[var] = out
        row["results"][var] = res

    for res in row["results"].values():
        if "median_ms" in res:
            res["derived_tflops"] = flops / (res["median_ms"] * 1e-3) / 1e12
    return row


def check_dispatch(stock, kv_heads, block_size) -> dict:
    """Qualified -> candidate bit-exact; unqualified -> stock bit-exact."""
    case = testing.make_paged_case(testing.CASES["chunk_offset"], num_kv_heads=kv_heads,
                                   block_size=block_size, device="cuda", seed=7)
    wrapper = dispatch.make_wrapper(stock)
    report = {}

    direct = torch.full_like(case["out"], float("nan"))
    dispatch.paged_prefill(case["q"], case["k"], case["v"], direct, case["cu_seqlens_q"],
                           case["seqused_k"], case["block_table"], case["softmax_scale"])
    via = torch.full_like(case["out"], float("nan"))
    dispatch.COUNTS.clear()
    wrapper(**testing.stock_kwargs(case, via))
    torch.cuda.synchronize()
    report["qualified_took_candidate"] = dispatch.COUNTS.get("candidate", 0) == 1
    report["qualified_bitexact_vs_direct"] = bool(torch.equal(direct, via))

    # Unqualified calls: a sliding window wider than every context (same math)
    # and a softcap (different math). Both must reach stock untouched.
    for label, over in {"sliding_window": {"window_size": (16383, 16383)},
                        "softcap": {"softcap": 50.0}}.items():
        kw_stock = testing.stock_kwargs(case, torch.full_like(case["out"], float("nan")))
        kw_stock.update(over)
        kw_wrap = dict(kw_stock, out=torch.full_like(case["out"], float("nan")))
        stock(**kw_stock)
        dispatch.COUNTS.clear()
        wrapper(**kw_wrap)
        torch.cuda.synchronize()
        report[label] = {
            "counts": dict(dispatch.COUNTS),
            "bitexact_vs_stock": bool(torch.equal(kw_stock["out"], kw_wrap["out"])),
        }
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", nargs="*", default=list(testing.CASES))
    ap.add_argument("--layouts", nargs="*", default=["hnd", "nhd"])
    ap.add_argument("--tp", type=int, choices=(1, 2), default=1,
                    help="Qwen3-8B heads per GPU: tp1 -> 32q/8kv, tp2 -> 16q/4kv")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--variants", nargs="*", default=list(build.VARIANTS))
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-stock", action="store_true")
    ap.add_argument("--check-dispatch", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA device required", file=sys.stderr)
        return 2
    kv_heads = 8 // args.tp
    stock, stock_err = (None, "disabled") if args.no_stock else stock_function()
    env = {"gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
           "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
           "python": platform.python_version(), "stock": stock_err or "vllm unified_attention"}
    try:
        import triton

        env["triton"] = triton.__version__
    except ImportError:
        pass
    try:
        import vllm

        env["vllm"] = vllm.__version__
    except Exception:
        pass
    manifest = json.loads(build.MANIFEST.read_text())
    env["candidate"] = {"source_sha256": manifest["source_sha256"],
                        "nvrtc": manifest["nvrtc_version"],
                        "variants": {k: {"cubin_sha256": v["cubin_sha256"], **v["ptxas"]}
                                     for k, v in manifest["variants"].items()}}
    print(json.dumps(env, indent=1))

    rows = []
    for name in args.cases:
        for layout in args.layouts:
            row = run_case(name, testing.CASES[name], layout, kv_heads, args.block_size,
                           args.variants, stock, args)
            rows.append(row)
            for impl, res in row["results"].items():
                if "skipped" in res:
                    print(f"{name:13s} {layout} {impl:8s} skipped: {res['skipped']}")
                    continue
                vs = res.get("max_abs_vs_stock")
                print(f"{name:13s} {layout} {impl:8s} max_abs={res['max_abs']:.2e} "
                      f"mean_abs={res['mean_abs']:.2e} nan={res['nan']} "
                      f"{'' if vs is None else f'vs_stock={vs:.2e} '}"
                      f"median={res['median_ms']:.3f}ms p90={res['p90_ms']:.3f}ms "
                      f"derived={res['derived_tflops']:.2f}TFLOP/s")
            torch.cuda.empty_cache()  # case tensors died with run_case

    result = {"env": env, "rows": rows}
    if stock is not None:
        result["stock_mma"] = stock_mma_report()
        print("stock kernel MMA:", json.dumps(result["stock_mma"]))
    if args.check_dispatch:
        if stock is None:
            result["dispatch"] = {"skipped": "needs vLLM stock function"}
        else:
            result["dispatch"] = check_dispatch(stock, kv_heads, args.block_size)
        print("dispatch:", json.dumps(result["dispatch"]))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
