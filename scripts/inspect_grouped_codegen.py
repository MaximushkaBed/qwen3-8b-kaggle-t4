"""Compile the grouped attention candidates for SM75 and collect ptxas register usage."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import re

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from bench_decode_attention import inputs
from qwen_t4_tensor_attention.grouped import _attend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    case = inputs(1, 4, 512, 'cpu')
    keys = ('q', 'out', 'k', 'v', 'block_table')
    strides = {key: list(case[key].stride()) for key in keys}
    params = ['*fp16'] * 4 + ['*fp32'] * 2 + ['*i32'] * 3
    names = _attend.arg_names
    signature = dict(zip(names, params + ['constexpr'] * (len(names) - len(params)), strict=True))
    # PyTorch allocations and the views constructed by this microbenchmark are 16-byte aligned.
    assert all(case[key].data_ptr() % 16 == 0 for key in (*keys, 'cu_seqlens_q', 'seqused_k'))
    attrs = {(idx,): [['tt.divisibility', 16]] for idx in range(len(params))}
    triton.knobs.nvidia.dump_ptxas_log = True
    triton.knobs.compilation.always_compile = True
    rows = []
    for width, warps in ((128, 4), (128, 8), (64, 4), (64, 8), (32, 4), (32, 8)):
        values = [*strides['q'][:2], *strides['out'][:2], *strides['k'][:3], *strides['v'][:3],
                  strides['block_table'][0], case['k'].shape[1], case['k'].shape[2],
                  case['softmax_scale'] * 1.4426950408889634, 8, 64, width]
        constants = dict(zip(names[len(params):], values, strict=True))
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            obj = triton.compile(ASTSource(_attend, signature, constants, attrs),
                                 target=GPUTarget('cuda', 75, 32), options=dict(num_warps=warps, num_stages=1))
        ptxas = log.getvalue()
        stores, loads = re.search(r'(\d+) bytes spill stores, (\d+) bytes spill loads', ptxas).groups()
        rows.append(dict(output_width=width, warps=warps, registers=int(re.search(r'Used (\d+) registers', ptxas)[1]),
                         spill_store_bytes=int(stores), spill_load_bytes=int(loads),
                         has_tensor_core_instruction='mma.sync' in obj.asm['ptx']))
    report = dict(triton=triton.__version__, target='sm_75', batch=1, query=4, context=512,
                  kv_partitions=8, keys_per_tile=64, strides=strides, variants=rows)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(rows))


if __name__ == '__main__':
    main()
