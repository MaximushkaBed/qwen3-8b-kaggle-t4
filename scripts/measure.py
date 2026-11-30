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
from urllib.request import urlopen

from launch import KIT, STATE


def sample(stop, samples, path):
    fields = ["index", "utilization.gpu", "memory.used", "clocks.current.sm", "power.draw", "temperature.gpu"]
    columns = ["gpu", "util_percent", "memory_MiB", "sm_clock_MHz", "power_W", "temperature_C"]
    help_text = subprocess.run(["nvidia-smi", "--help-query-gpu"], capture_output=True, text=True).stdout
    available = set(re.findall(r'"([a-z0-9._]+)"', help_text))
    extra = [("clocks.current.memory", "memory_clock_MHz"), ("pstate", "pstate"),
             ("pcie.link.gen.current", "pcie_generation"), ("pcie.link.width.current", "pcie_width")]
    for reason in ("clocks_event_reasons.active", "clocks_throttle_reasons.active"):
        if reason in available:
            extra.append((reason, "clock_reason_mask"))
            break
    for field, column in extra:
        if field in available:
            fields.append(field)
            columns.append(column)
    command = ["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["monotonic_s", *columns])
        while not stop.is_set():
            output = subprocess.check_output(command, text=True)
            stamp = time.monotonic()
            for gpu, util, memory, *hardware in csv.reader(output.splitlines(), skipinitialspace=True):
                row = (stamp, int(gpu), int(util), int(memory))
                writer.writerow((*row, *hardware))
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


def snapshot_metrics(folder, ports, scenario, phase, marker_time):
    keys = ("vllm:prefix_cache_", "vllm:num_preemptions", "vllm:num_requests_",
            "vllm:kv_cache_usage_perc", "vllm:spec_decode_", "vllm:generation_tokens",
            "vllm:prompt_tokens", "vllm:request_queue_time_seconds",
            "vllm:request_prefill_time_seconds", "vllm:request_decode_time_seconds",
            "vllm:iteration_tokens_total", "vllm:request_prefill_kv_computed_tokens",
            "vllm:request_time_per_output_token_seconds")
    with (folder / "engine-metrics.jsonl").open("a") as log:
        for port in ports:
            record = dict(scenario=scenario, phase=phase, port=port, marker_time=marker_time,
                          sampled_at=time.monotonic())
            try:
                with urlopen(f"http://127.0.0.1:{port}/metrics", timeout=2) as response:
                    lines = response.read().decode().splitlines()
                record["observations"] = [line for line in lines if line.startswith(keys)
                                          and "_bucket{" not in line]
            except OSError as exc:
                record["error"] = str(exc)
            log.write(json.dumps(record) + "\n")


def measure(smoke, baseline, quality_only=False):
    state = json.loads(STATE.read_text())
    folder = Path(state["folder"])
    if smoke:
        folder = folder / "smoke"
        folder.mkdir(exist_ok=False)
    if (folder / "run.json").exists():
        raise RuntimeError("This experiment already has load data")
    bonus = state["profile"] in ("bonus-baseline", "bonus-native")
    model_args = ["--model", "qwen3-30b-a3b"] if bonus else []
    if baseline:
        previous = json.loads((baseline / "launch.json").read_text())
        if (previous["profile"] != ("bonus-baseline" if bonus else "baseline") or previous["session"] != state["session"]
                or previous["kit_sha256"] != state["kit_sha256"]):
            raise RuntimeError("Baseline must use this session and contest kit")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyarrow", "aiohttp", "transformers", "huggingface_hub"], check=True)
    (folder / "packages.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "list", "--format=freeze"], text=True))
    if not smoke:
        run([sys.executable, "quality.py", *model_args, "--out", folder / "quality.json"], folder / "quality.log")
        if quality_only:
            return

    spans = {}
    ports = (8100, 8101) if state["profile"].startswith(("awq-replicas", "gptq8-replicas", "w8a8-replicas", "mlp-awq-replicas")) else (8000,)
    metrics = ThreadPoolExecutor(max_workers=1)
    snapshots = []
    def marker(line, stamp):
        start = re.match(r"== (S[1-4]): window (\d+) s", line)
        end = re.match(r"\s+(S[1-4]): \d+ requests,", line)
        if start:
            spans[start[1]] = [stamp, stamp + int(start[2])]
            snapshots.append(metrics.submit(snapshot_metrics, folder, ports, start[1], "start", stamp))
        if end:
            span = spans[end[1]]
            span[1] = min(stamp, span[1])
            snapshots.append(metrics.submit(snapshot_metrics, folder, ports, end[1], "end", stamp))

    samples = []
    done = threading.Event()
    pool = ThreadPoolExecutor(max_workers=1)
    monitor = pool.submit(sample, done, samples, folder / "gpu.csv")
    try:
        cmd = [sys.executable, "-u", "loadgen.py", *model_args, "--out", folder / "run.json"]
        if smoke:
            cmd += ["--scale-time", "0.05", "--scale-clients", "0.25"]
        run(cmd, folder / "loadgen.log", marker)
    finally:
        done.set()
        pool.shutdown()
        metrics.shutdown()
        monitor.result()
        for snapshot in snapshots:
            snapshot.result()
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
        run(cmd + (["--baseline", "baseline_30b.json"] if bonus else []), folder / "score-published.txt")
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
