"""Replay stock split-KV and native prefill on short Qwen TP2 decode/verify batches."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics

import torch

from bench_t4_tensor_attention import dispatch, reference, stock_function, testing


def inputs(batch, query, context, device, kv_heads=4):
    # Deterministic ragged histories, including partial last cache pages.
    specs = [(query, context - (i * 13 % (context // 4))) for i in range(batch)]
    return testing.make_paged_case(specs, num_kv_heads=kv_heads, block_size=64, layout="nhd",
                                   device=device, seed=9031)


def expected(case):
    return reference.paged_causal_reference(
        case["q"], case["k"], case["v"], case["cu_seqlens_q"], case["seqused_k"],
        case["block_table"], case["softmax_scale"])


def stock_args(case, segments):
    kw = testing.stock_kwargs(case, torch.full_like(case["out"], float("nan")))
    if segments:
        tokens, heads, dim = case["q"].shape
        shape = (tokens, heads, segments)
        kw.update(seq_threshold_3D=tokens, num_par_softmax_segments=segments,
                  softmax_segm_output=torch.empty((*shape, dim), device=case["q"].device, dtype=torch.float32),
                  softmax_segm_max=torch.empty(shape, device=case["q"].device, dtype=torch.float32),
                  softmax_segm_expsum=torch.empty(shape, device=case["q"].device, dtype=torch.float32))
    return kw


def capture(call):
    call()  # allocate/compile before graph capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    return graph


def replay_us(graph, count=32):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(count):
        graph.replay()
    end.record()
    end.synchronize()
    return 1000 * start.elapsed_time(end) / count


def check_replays(case, variants):
    ref = expected(case)
    worst = {}
    for name, (graph, out) in variants.items():
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out.float(), ref, rtol=0.01, atol=0.004)
        worst[name] = (out.float() - ref).abs().max().item()
    return worst


def run_case(stock, batch, query, context, kv_heads=4):
    case = inputs(batch, query, context, "cuda", kv_heads)
    variants = {}
    keepalive = []  # graph replay uses the original scratch and descale pointers
    for segments in (0, 4, 8, 16, 32):
        kw = stock_args(case, segments)
        keepalive.append(kw)
        name = f"split{segments}" if segments else "unsplit"
        variants[name] = (capture(lambda: stock(**kw)), kw["out"])
    for variant in ("tg1_n32", "tg2_n32"):
        out = torch.full_like(case["out"], float("nan"))
        def native():
            dispatch.run_kernel(case["q"], case["k"], case["v"], out, case["cu_seqlens_q"],
                                case["seqused_k"], case["block_table"], case["softmax_scale"], variant)
        variants[variant] = (capture(native), out)

    errors = [check_replays(case, variants)]
    # Keep graph shapes/addresses fixed and change live metadata and physical page mappings.
    contexts = case["seqused_k"].clone()
    pages = case["block_table"].clone()
    case["seqused_k"].sub_(1)
    if context >= 256:
        # Both pages are populated for every sequence, even with the shortened histories.
        case["block_table"][:, :2].copy_(pages[:, [1, 0]])
    errors.append(check_replays(case, variants))
    case["seqused_k"].copy_(contexts)
    case["block_table"].copy_(pages)

    order = list(variants)
    rng = random.Random(2773)
    samples = {name: [] for name in order}
    for _ in range(7):
        rng.shuffle(order)
        for name in order:
            samples[name].append(replay_us(variants[name][0]))
    baseline = "split16" if batch <= 128 // kv_heads else "unsplit"
    times = {k: statistics.median(v) for k, v in samples.items()}
    return dict(batch=batch, query=query, context=context, kv_heads=kv_heads, stock_default=baseline,
                median_us=times, samples_us=samples, max_abs=errors,
                best_speedup=times[baseline] / min(times.values()))


def cpu_check():
    case = inputs(4, 4, 257, "cpu")
    ref = expected(case)
    kw = stock_args(case, 8)
    assert tuple(kw["softmax_segm_output"].shape) == (16, 16, 8, 128)
    assert kw["softmax_segm_max"].shape == kw["softmax_segm_expsum"].shape == (16, 16, 8)
    assert stock_args(case, 0)["num_par_softmax_segments"] is None
    pages = case["block_table"][:, [1, 0]].clone()
    case["block_table"][:, :2].copy_(pages)
    case["seqused_k"].sub_(1)
    moved = expected(case)
    assert torch.isfinite(moved).all() and (moved - ref).abs().max() > 0.01
    print("Paged fixture, FP32 reference and split scratch passed on CPU.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--kv-heads", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    if args.cpu_check:
        cpu_check()
    else:
        if not args.out:
            parser.error("--out is required for the GPU benchmark")
        stock, error = stock_function()
        if error or torch.cuda.get_device_capability() != (7, 5):
            raise RuntimeError(error or "A T4 is required")
        import inspect
        import vllm
        source = Path(inspect.getfile(stock))
        result = dict(vllm=vllm.__version__, backend_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      gpu=torch.cuda.get_device_name(), rows=[])
        for batch, ctx in [(1, 512), (1, 2048), (8, 512), (32, 512), (32, 1024), (64, 384)]:
            for query in (1, 4):
                row = run_case(stock, batch, query, ctx, args.kv_heads)
                result["rows"].append(row)
                args.out.write_text(json.dumps(result, indent=2) + "\n")
                print(batch, query, ctx, row["median_us"], flush=True)
