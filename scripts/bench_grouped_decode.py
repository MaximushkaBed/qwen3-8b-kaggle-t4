"""Measure packed GQA query rows and split-KV reductions on short SM75 decode batches."""
import argparse
import json
from pathlib import Path
import random
import statistics

import torch
import triton
import triton.language as tl

from bench_decode_attention import capture, expected, inputs, replay_us, stock_args
from bench_t4_tensor_attention import dispatch, stock_function


@triton.jit
def _attend(Q, K, V, Out, Partial, LogZ, Offsets, Context, Table,
            qst: tl.constexpr, qsh: tl.constexpr, ost: tl.constexpr, osh: tl.constexpr,
            ksb: tl.constexpr, kst: tl.constexpr, ksh: tl.constexpr,
            vsb: tl.constexpr, vst: tl.constexpr, vsh: tl.constexpr,
            tst: tl.constexpr, page: tl.constexpr, kv_heads: tl.constexpr,
            scale: tl.constexpr, splits: tl.constexpr, tile: tl.constexpr):
    seq, head, part = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    first = tl.load(Offsets + seq)
    length = tl.load(Offsets + seq + 1) - first
    ctx = tl.load(Context + seq)
    if length == 0:
        return
    # Four consecutive heads share the same K/V. Up to four query tokens fill
    # the 16 rows of a single tensor-core tile.
    row, dim = tl.arange(0, 16), tl.arange(0, 128)
    token = row // 4
    q_head = head * 4 + row % 4
    q = tl.load(Q + ((first + token) * qst + q_head * qsh)[:, None] + dim[None, :],
                token[:, None] < length, 0)
    m = tl.full((16,), -1.e30, tl.float32)
    denom = tl.full((16,), 0, tl.float32)
    acc = tl.full((16, 128), 0, tl.float32)
    tiles = tl.cdiv(ctx, tile)
    begin = tiles * part // splits
    end = tiles * (part + 1) // splits
    for block in range(begin, end):
        pos = block * tile + tl.arange(0, tile)
        ids = tl.load(Table + seq * tst + pos // page, pos < ctx, 0)
        ko = ids * ksb + (pos % page) * kst + head * ksh
        vo = ids * vsb + (pos % page) * vst + head * vsh
        k = tl.load(K + ko[:, None] + dim[None, :], pos[:, None] < ctx, 0)
        v = tl.load(V + vo[:, None] + dim[None, :], pos[:, None] < ctx, 0)
        logits = tl.dot(q, tl.trans(k)) * scale
        valid = (pos[None, :] < ctx) & (pos[None, :] <= (ctx - length + token)[:, None])
        logits = tl.where(valid, logits, -1.e30)
        next_m = tl.maximum(m, tl.max(logits, axis=1))
        old_weight = tl.exp2(m - next_m)
        p = tl.where(valid, tl.exp2(logits - next_m[:, None]), 0.)
        acc = acc * old_weight[:, None] + tl.dot(p.to(tl.float16), v)
        denom = denom * old_weight + tl.sum(p, axis=1)
        m = next_m
    norm = tl.where(denom > 0., denom, 1.)
    acc /= norm[:, None]
    if splits == 1:
        offsets = (first + token) * ost + q_head * osh
        tl.store(Out + offsets[:, None] + dim[None, :], acc, token[:, None] < length)
    else:
        index = ((seq * kv_heads + head) * splits + part) * 16 + row
        tl.store(Partial + index[:, None] * 128 + dim[None, :], acc)
        tl.store(LogZ + index, tl.where(denom > 0., m + tl.log2(norm), -1.e30))


@triton.jit
def _merge(Partial, LogZ, Out, Offsets, ost: tl.constexpr, osh: tl.constexpr,
           heads: tl.constexpr, splits: tl.constexpr):
    seq, head, row = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    first = tl.load(Offsets + seq)
    if first + row // 4 >= tl.load(Offsets + seq + 1):
        return
    part, dim = tl.arange(0, splits), tl.arange(0, 128)
    index = ((seq * heads + head) * splits + part) * 16 + row
    z = tl.load(LogZ + index)
    w = tl.exp2(z - tl.max(z, axis=0))
    a = tl.load(Partial + index[:, None] * 128 + dim[None, :])
    result = tl.sum(a * w[:, None], axis=0) / tl.sum(w, axis=0)
    tl.store(Out + (first + row // 4) * ost + (head * 4 + row % 4) * osh + dim, result)


def grouped(case, splits, tile):
    q, k, v = (case[key] for key in ('q', 'k', 'v'))
    cu, ctx, table = (case[key] for key in ('cu_seqlens_q', 'seqused_k', 'block_table'))
    out = torch.full_like(case['out'], float('nan'))
    shape = (ctx.numel(), k.shape[2], splits, 16)
    partial = torch.empty((*shape, 128) if splits > 1 else (1,), device=q.device, dtype=torch.float32)
    logz = torch.empty(shape if splits > 1 else (1,), device=q.device, dtype=torch.float32)

    def launch():
        compiled = _attend[shape[:3]](q, k, v, out, partial, logz, cu, ctx, table, *q.stride()[:2],
                           *out.stride()[:2], *k.stride()[:3], *v.stride()[:3], table.stride(0),
                           k.shape[1], k.shape[2], case['softmax_scale'] * 1.4426950408889634,
                           splits, tile, num_warps=4, num_stages=1)
        if splits > 1:
            _merge[(ctx.numel(), k.shape[2], 16)](partial, logz, out, cu,
                    *out.stride()[:2], k.shape[2], splits, num_warps=2)
        return compiled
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
        for batch, ctx in [(1, 512), (1, 2048), (8, 512), (32, 512), (32, 1024), (64, 384)]:
            for query in (1, 4):
                row = run_case(stock, batch, query, ctx)
                report['rows'].append(row)
                args.out.write_text(json.dumps(report, indent=2))
                print(batch, query, ctx, row['median_us'], flush=True)
