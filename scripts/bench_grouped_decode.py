"""Measure packed GQA query rows and split-KV reductions on short SM75 decode batches."""
import argparse
import json
from pathlib import Path
import random
import statistics

import torch

from bench_decode_attention import capture, expected, inputs, replay_us, stock_args
from bench_t4_tensor_attention import dispatch, stock_function


from qwen_t4_tensor_attention import grouped as kernels


def grouped(case, splits, tile, out_tile=128, warps=4):
    out = torch.full_like(case['out'], float('nan'))
    buffers = kernels.scratch(out.device, case['seqused_k'].shape[0], case['k'].shape[2], splits)

    def launch():
        return kernels.launch(case['q'], case['k'], case['v'], out, case['cu_seqlens_q'],
                              case['seqused_k'], case['block_table'], case['softmax_scale'],
                              buffers, splits, tile, out_tile, warps)
    return launch, out


def check(case, variants, valid):
    reference = expected(case)[:valid]
    for name, (launch, out) in variants.items():
        out.fill_(float('nan'))
        launch()
        torch.testing.assert_close(out[:valid].float(), reference, rtol=.01, atol=.004, msg=lambda msg: name + ': ' + msg)
        assert torch.isnan(out[valid:]).all(), name


def cpu_check():
    case = inputs(3, 4, 65, 'cpu')
    case['cu_seqlens_q'].copy_(torch.tensor([0, 1, 5, 5]))
    variants = {f'split{s}': grouped(case, s, 32) for s in (1, 4, 8)}
    variants['tile64'] = grouped(case, 4, 64)
    variants['out64'] = grouped(case, 4, 64, 64)
    variants['out32'] = grouped(case, 1, 32, 32, 8)
    check(case, variants, 5)
    case['cu_seqlens_q'].copy_(torch.tensor([0, 4, 4, 6]))
    case['seqused_k'].sub_(1)
    check(case, variants, 6)
    print('Packed heads, causal offsets, empty splits, and padded query rows match the FP32 reference.')


def run_case(stock, batch, query, context):
    case = inputs(batch, query, context, 'cuda')
    out = torch.empty_like(case['out'])
    def native():
        dispatch.run_kernel(case['q'], case['k'], case['v'], out, case['cu_seqlens_q'],
                            case['seqused_k'], case['block_table'], case['softmax_scale'], 'tg1_n32')
    kw = stock_args(case, 16 if batch <= 32 else 0)
    variants = {'stock': (lambda: stock(**kw), kw['out']), 'native': (native, out)}
    for split in (1, 4, 8):
        for tile in (32, 64):
            variants[f'grouped-s{split}-n{tile}'] = grouped(case, split, tile)
    if batch == 1:
        for width, warps in ((128, 8), (64, 4), (64, 8), (32, 4), (32, 8)):
            variants[f'grouped-s8-n64-out{width}-w{warps}'] = grouped(case, 8, 64, width, warps)
    codegen = {}
    for name, (call, _) in variants.items():
        if name.startswith('grouped'):
            compiled = call()
            ptx = compiled.asm['ptx']
            codegen[name] = dict(has_mma='mma.sync' in ptx, registers=compiled.n_regs, spills=compiled.n_spills)
    graphs = {name: capture(call) for name, (call, _) in variants.items()}
    measured = {name: (graph.replay, variants[name][1]) for name, graph in graphs.items()}
    check(case, measured, batch * query)
    case['seqused_k'].sub_(1)
    case['block_table'][:, :2] = case['block_table'][:, [1, 0]]
    check(case, measured, batch * query)
    samples = {name: [] for name in graphs}
    order = list(graphs)
    rng = random.Random(1981)
    for _ in range(7):
        rng.shuffle(order)
        for name in order:
            samples[name].append(replay_us(graphs[name]))
    return dict(batch=batch, query=query, context=context, codegen=codegen, samples_us=samples,
                median_us={name: statistics.median(values) for name, values in samples.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--cpu-check', action='store_true')
    parser.add_argument('--single-only', action='store_true', help='Time the four single-request shapes')
    args = parser.parse_args()
    if args.cpu_check:
        cpu_check()
    else:
        if not args.out:
            parser.error('--out is required')
        stock, error = stock_function()
        if error or torch.cuda.get_device_capability() != (7, 5):
            raise RuntimeError(error or 'A T4 is required')
        report = dict(device=torch.cuda.get_device_name(), rows=[])
        shapes = [(1, 512), (1, 2048)]
        if not args.single_only:
            shapes.extend([(8, 512), (32, 512), (32, 1024), (64, 384)])
        for batch, ctx in shapes:
            for query in (1, 4):
                row = run_case(stock, batch, query, ctx)
                report['rows'].append(row)
                args.out.write_text(json.dumps(report, indent=2))
                print(batch, query, ctx, row['median_us'], flush=True)
