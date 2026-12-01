"""Identify TP2 vocabulary projections and their matching NCCL all-gathers in release T4 traces."""
import argparse
from collections import Counter
import gzip
from itertools import groupby, pairwise
import json
from pathlib import Path

# Columns per rank and tile widths of the cuBLAS kernels in the captured release.
TARGET_GRIDS = {(8, 594, 1), (594, 1, 1)}  # ceil(75,968 / 128)
DRAFT_GRIDS = {(4000, 1, 1), (8, 125, 1), (125, 1, 1), (63, 1, 1)}  # 16,000 / (4, 128, 256)


def attribute(path):
    with gzip.open(path, "rt") as stream:
        kernels = [e for e in json.load(stream)["traceEvents"] if e.get("cat") == "kernel" and e.get("dur", 0) > 0]
    kernels.sort(key=lambda e: (e["args"]["stream"], e["ts"]))
    counts, projection_us, gather_us = Counter(), Counter(), Counter()
    for _, events in groupby(kernels, key=lambda e: e["args"]["stream"]):
        for matmul, gather in pairwise(events):
            if "allgather" not in gather["name"].lower():
                continue
            name = matmul["name"].lower()
            grid = tuple(matmul["args"]["grid"])
            if not ("gemm" in name or "gemv" in name) or grid not in TARGET_GRIDS | DRAFT_GRIDS:
                raise ValueError(f"Unrecognized projection before {gather['name']}: {name}, {grid}")
            model = "target" if grid in TARGET_GRIDS else "draft"
            counts[model] += 1
            projection_us[model] += matmul["dur"]
            gather_us[model] += gather["dur"]
    if counts.total() != sum("allgather" in k["name"].lower() for k in kernels) or set(counts) != {"target", "draft"}:
        raise ValueError(f"Incomplete vocabulary projection trace: {path.name}")
    return dict(trace=path.name, summed_device_us=sum(k["dur"] for k in kernels),
                projections=dict(counts), projection_us=dict(projection_us), allgather_us=dict(gather_us))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps([attribute(p) for p in sorted(args.traces)], indent=2) + "\n")
