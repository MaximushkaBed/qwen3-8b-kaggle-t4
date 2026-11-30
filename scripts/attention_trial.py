"""Run synthetic T4 benchmarks, profile the leading server, then measure one candidate."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from launch import WORK, start, stop
from prepare import install_runtime

SCRIPTS = Path(__file__).resolve().parent
RESULTS = WORK / "results"


def benchmark(script, filename, *options):
    out = RESULTS / filename
    with out.with_suffix(".log").open("w") as stream:
        try:
            subprocess.run([sys.executable, "-u", SCRIPTS / script, *options, out], check=True,
                           stdout=stream, stderr=subprocess.STDOUT, timeout=1200)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            print(f"{script}: {exc}; see {stream.name}", flush=True)
            return {}
    return json.loads(out.read_text())


def native_speed(report):
    dispatch = report.get("dispatch", {})
    if not (dispatch.get("qualified_took_candidate") and dispatch.get("qualified_bitexact_vs_direct")
            and all(dispatch.get(k, {}).get("bitexact_vs_stock") for k in ("sliding_window", "softcap"))):
        return {}
    rows = report.get("rows", [])
    workloads = {"paged_mixed", "chunk_offset", "long_chunk", "long_prefill"}
    if {row["case"] for row in rows} != workloads:
        return {}
    candidates = {}
    for variant in report["env"]["candidate"]["variants"]:
        speeds = []
        for row in rows:
            stock = row["results"].get("stock", {})
            trial = row["results"].get(variant, {})
            if not (stock.get("nan") == trial.get("nan") == 0
                    and stock["max_abs"] < .005 and trial["max_abs"] < .005
                    and trial["max_abs"] <= 2 * stock["max_abs"] + .001
                    and trial["mean_abs"] <= 2 * stock["mean_abs"] + .00015):
                break
            speeds.append(stock["median_ms"] / trial["median_ms"])
        if len(speeds) == len(rows) and min(speeds) >= .95:
            geomean = math.prod(speeds) ** (1 / len(speeds))
            if geomean >= 1.15:
                candidates[variant] = geomean
    return candidates


def tile_fast(report):
    rows = {r["case"]: r for r in report.get("results", [])}
    return (all(r["ok"] for r in rows.values())
            and rows.get("q2048", {}).get("path") == "tuned"
            and rows["q2048"]["speedup"] >= 1.3
            and rows.get("mixed_2048_dec30", {}).get("speedup", 0) >= .95)


def main():
    RESULTS.mkdir(exist_ok=True, parents=True)
    install_runtime(next(Path("/kaggle/input").rglob("qwen3-t4-wheel-cache*/wheels/manifest.json"), None))
    native = benchmark("bench_t4_tensor_attention.py", "attention-native.json", "--tp", "2",
                       "--block-size", "64", "--layouts", "nhd", "--iters", "12", "--check-dispatch", "--out")
    tile = benchmark("bench_t4_prefill.py", "attention-tile.json", "--iters", "12", "--json")
    benchmark("bench_packed_batch.py", "packed-tp2-batches.json", "bench", "--warmup", "5",
              "--repeats", "12", "--inner", "5", "--out")
    speeds = native_speed(native)
    profiles = ["fp16-tp-matched", "fp16-tp-eagle3"]
    if speeds:
        variant = max(speeds, key=speeds.get)
        os.environ["QWEN_T4_TENSOR_ATTN_VARIANT"] = variant
        profiles += ["fp16-tp-tensor-attention", "fp16-tp-eagle3-tensor-attention"]
    elif tile_fast(tile):
        profiles += ["fp16-tp-prefill-tile", "fp16-tp-eagle3-prefill-tile"]
    else:
        profiles += ["fp16-tp-eagle3-cache-window"]
    selection = {"eligible_native_variants": speeds, "selected_variant": os.environ.get("QWEN_T4_TENSOR_ATTN_VARIANT"),
                 "tile_passed": tile_fast(tile), "full_server_profiles": profiles}
    (RESULTS / "attention-selection.json").write_text(json.dumps(selection, indent=2))
    print(selection, flush=True)
    try:
        start("fp16-tp-eagle3-profile", time.monotonic())
        try:
            subprocess.run([sys.executable, SCRIPTS / "profile_prefill.py"], check=True, timeout=600)
        finally:
            stop()
    except (RuntimeError, TimeoutError, subprocess.SubprocessError) as exc:
        print(f"Device profiling failed: {exc}", flush=True)
    subprocess.run([sys.executable, "-u", SCRIPTS / "paired.py", "--trace-completions", *profiles],
                   check=True)


if __name__ == "__main__":
    main()
