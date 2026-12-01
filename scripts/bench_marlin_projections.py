"""Compare GPTQ projection kernels at the per-rank shapes of the Qwen3-8B release."""
import argparse
import json
from pathlib import Path
import random
import statistics
import time

import torch


# K input channels, N output channels on one TP2 rank.
SHAPES = {'qkv': (4096, 3072), 'attention_out': (2048, 4096),
          'gate_up': (4096, 12288), 'down': (6144, 4096)}


def relative_rms(actual, reference):
    return ((actual.float() - reference).norm() / reference.norm()).item()


def capture(fn):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    return graph, output


def elapsed(graph):
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(24):
        graph.replay()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1000 / 24


def run_shape(name, k, n, report, out):
    from vllm import _custom_ops as ops
    from vllm.scalar_type import scalar_types
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        MARLIN_MAX_BLOCKS_PER_SM, marlin_make_workspace_new)
    from vllm.model_executor.layers.quantization.utils.marlin_utils_test import marlin_quantize

    w = torch.randn((k, n), device='cuda', dtype=torch.float16) * (k ** -0.5)
    q8, q4 = scalar_types.uint8b128, scalar_types.uint4b8
    w8, b8, s8 = marlin_quantize(w, q8, 128)
    w4, b4, s4 = marlin_quantize(w, q4, 128)
    # F.linear on a contiguous [N,K] dense parameter matches a served linear layer.
    dense = w8.T.contiguous()
    workspace = marlin_make_workspace_new(w.device, MARLIN_MAX_BLOCKS_PER_SM)
    rng = random.Random(813)
    for m in (1, 4, 32, 128):
        x = torch.randn((m, k), device=w.device, dtype=w.dtype)
        def gemm(weights, scales, qtype, fp32_reduce):
            return ops.marlin_gemm(x, None, weights, None, scales, None, None, workspace,
                                   qtype, m, n, k, False, fp32_reduce, False)
        calls = {'w8_fp32_reduce': lambda: gemm(b8, s8, q8, True),
                 'w8_fp16_reduce': lambda: gemm(b8, s8, q8, False),
                 'w8_dense_fp16': lambda: torch.nn.functional.linear(x, dense),
                 'w4_fp32_reduce': lambda: gemm(b4, s4, q4, True)}
        graphs = {variant: capture(fn) for variant, fn in calls.items()}
        ref8 = x.float() @ w8.float()
        ref4 = x.float() @ w4.float()
        ref_original = x.float() @ w.float()
        errors = {}
        for variant, (graph, output) in graphs.items():
            graph.replay()
            expected = ref4 if variant.startswith('w4') else ref8
            err = relative_rms(output, expected)
            if not err < 0.015:
                raise RuntimeError(f'{name}/{m}/{variant}: kernel relative RMS error {err}')
            errors[variant] = {'vs_own_dequant_fp32': err, 'vs_original_fp32': relative_rms(output, ref_original)}
        # Compare every variant to a stock timing immediately before and after it.
        base = graphs['w8_fp32_reduce'][0]
        until = time.monotonic() + .45
        while time.monotonic() < until:
            elapsed(base)
        samples = {key: [] for key in graphs}
        for _ in range(7):
            order = list(graphs)
            rng.shuffle(order)
            for key in order:
                before, value, after = elapsed(base), elapsed(graphs[key][0]), elapsed(base)
                samples[key].append([before, value, after])
        summary = {key: statistics.median((before + after) / (2 * value) for before, value, after in rows)
                   for key, rows in samples.items()}
        report['rows'].append(dict(projection=name, m=m, k=k, n=n, errors=errors,
                                   bracket_us=samples, median_speedup_vs_w8=summary))
        out.write_text(json.dumps(report, indent=2) + '\n')
        print(name, m, summary, flush=True)
        del graphs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.get_device_capability() != (7, 5):
        raise RuntimeError('The projection timing needs a T4')
    torch.manual_seed(1291)
    torch.set_float32_matmul_precision('highest')
    report = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, seed=1291,
                  source='Seeded normal weights, group size 128, synthetic activations', rows=[])
    for name in ('gate_up', 'down', 'qkv', 'attention_out'):
        run_shape(name, *SHAPES[name], report, args.out)


if __name__ == '__main__':
    main()
