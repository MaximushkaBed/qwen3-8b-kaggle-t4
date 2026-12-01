"""Recover target projection time from the two-rank release CUDA traces."""
import argparse
from collections import Counter
import gzip
from itertools import groupby
import json
from pathlib import Path

PROJECTIONS = ('qkv', 'attention_out', 'gate_up', 'down')
FOLLOWING_KERNEL = (('attention', 'paged_prefill', 'attn'), ('allreduce', 'all_reduce'),
                    ('silu',), ('allreduce', 'all_reduce'))


def is_marlin(event):
    return 'marlin::Marlin<' in event['name']


def attribute(path):
    with gzip.open(path, 'rt') as source:
        events = sorted((e for e in json.load(source)['traceEvents']
                         if e.get('cat') == 'kernel' and e.get('ph') == 'X'), key=lambda e: e['ts'])
    streams = {e['args']['stream'] for e in events if is_marlin(e)}
    if len(streams) != 1:
        raise ValueError(f'Expected one target compute stream in {path}')
    stream, = streams
    groups = [(flag, list(g)) for flag, g in groupby((e for e in events if e['args']['stream'] == stream),
                                                     key=is_marlin)]
    durations = Counter()
    calls = Counter()
    split_calls = Counter()
    for position, (flag, kernels) in enumerate(groups):
        if not flag:
            continue
        # A single projection can issue two adjacent Marlin kernels when M is split.
        phase = calls.total() % len(PROJECTIONS)
        following = groups[position + 1][1] if position + 1 < len(groups) else []
        if not any(tag in e['name'].lower() for e in following for tag in FOLLOWING_KERNEL[phase]):
            raise ValueError(f'Unexpected event sequence after {PROJECTIONS[phase]} in {path.name}')
        name = PROJECTIONS[phase]
        durations[name] += sum(e['dur'] for e in kernels)
        calls[name] += 1
        split_calls[name] += len(kernels) > 1
    if not calls or calls.total() % (36 * len(PROJECTIONS)):
        raise ValueError(f'Incomplete 36-layer target forward in {path.name}')
    total = sum(e['dur'] for e in events)
    return dict(trace=path.name, target_forwards=calls.total() // (36 * len(PROJECTIONS)),
                summed_device_us=total, projection_us=dict(durations), calls=dict(calls),
                calls_with_multiple_kernels=dict(split_calls),
                fraction_of_device_kernel_time={name: dur / total for name, dur in durations.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('traces', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps([attribute(p) for p in sorted(args.traces)], indent=2) + '\n')
