"""Run the unchanged contest clients and align GPU samples with their scenario markers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import threading
import time

from launch import KIT, STATE


def sample(stop, samples, path):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["monotonic_s", "gpu", "util_percent", "memory_MiB"])
        while not stop.is_set():
            output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
                                              "--format=csv,noheader,nounits"], text=True)
            stamp = time.monotonic()
            for gpu, util, memory in csv.reader(output.splitlines(), skipinitialspace=True):
                row = (stamp, int(gpu), int(util), int(memory))
                writer.writerow(row)
                samples.append(row)
            stream.flush()
            stop.wait(1)


def run(command, logfile, callback=None):
    with logfile.open("w") as log, subprocess.Popen(command, cwd=KIT, stdout=subprocess.PIPE,
                                                     stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
        for line in proc.stdout:
            if callback:
                callback(line, time.monotonic())
            print(line, end="", flush=True)
            log.write(line)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)


def measure(smoke, baseline, quality_only=False):
    state = json.loads(STATE.read_text())
    folder = Path(state["folder"])
    if smoke:
        folder = folder / "smoke"
        folder.mkdir(exist_ok=False)
    if (folder / "run.json").exists():
        raise RuntimeError("This experiment already has load data")
    if baseline:
        previous = json.loads((baseline / "launch.json").read_text())
        if (previous["profile"] != "baseline" or previous["session"] != state["session"]
                or previous["kit_sha256"] != state["kit_sha256"]):
            raise RuntimeError("Baseline must use this session and contest kit")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyarrow", "aiohttp", "transformers", "huggingface_hub"], check=True)
    (folder / "packages.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "list", "--format=freeze"], text=True))
    if not smoke:
        run([sys.executable, "quality.py", "--out", folder / "quality.json"], folder / "quality.log")
        if quality_only:
            return

    spans = {}
    def marker(line, stamp):
        start = re.match(r"== (S[1-4]): window (\d+) s", line)
        end = re.match(r"\s+(S[1-4]): \d+ requests,", line)
        if start:
            spans[start[1]] = [stamp, stamp + int(start[2])]
        if end:
            span = spans[end[1]]
            span[1] = min(stamp, span[1])

    samples = []
    done = threading.Event()
    pool = ThreadPoolExecutor(max_workers=1)
    monitor = pool.submit(sample, done, samples, folder / "gpu.csv")
    try:
        cmd = [sys.executable, "-u", "loadgen.py", "--out", folder / "run.json"]
        if smoke:
            cmd += ["--scale-time", "0.05", "--scale-clients", "0.25"]
        run(cmd, folder / "loadgen.log", marker)
    finally:
        done.set()
        pool.shutdown()
        monitor.result()
    gpu_summary = {}
    for sc, (start, end) in spans.items():
        gpu_summary[sc] = {}
        for gpu in (0, 1):
            values = [u for t, i, u, _ in samples if i == gpu and start <= t < end]
            gpu_summary[sc][gpu] = {"mean_util": statistics.mean(values) if values else None, "samples": len(values)}
    print("GPU:", json.dumps(gpu_summary), flush=True)
    (folder / "gpu-summary.json").write_text(json.dumps(gpu_summary, indent=2))
    (folder / "scenario-spans.json").write_text(json.dumps(spans, indent=2))
    if not smoke:
        cmd = [sys.executable, "score.py", "--run", folder / "run.json", "--quality", folder / "quality.json"]
        run(cmd, folder / "score-published.txt")
        if baseline:
            run(cmd + ["--baseline", baseline / "run.json", "--baseline-quality", baseline / "quality.json"],
                folder / "score-same-session.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--quality-only", action="store_true")
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    measure(args.smoke, args.baseline, args.quality_only)
