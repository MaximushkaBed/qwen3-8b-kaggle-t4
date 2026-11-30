"""Run the pinned vLLM CUDA-graph all-reduce benchmark at Qwen3-8B tensor sizes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

from launch import STATE, WORK, terminate

REVISION = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
URL = f"https://raw.githubusercontent.com/vllm-project/vllm/{REVISION}/benchmarks/kernels/benchmark_device_communicators.py"
SHA256 = "435428d18d0d01a9a5df9e5c97e3a1860d0237025eb34d974ae6a919a3aa9fe4"
SIZES = (1, 8, 32, 64, 256, 512)


def adapt(source):
    if hashlib.sha256(source).hexdigest() != SHA256:
        raise ValueError("Unexpected upstream benchmark hash")
    text = source.decode()
    replacements = (
        ("HIDDEN_SIZE = 8192", "HIDDEN_SIZE = 4096"),
        ("BENCHMARK_DTYPE = torch.bfloat16", "BENCHMARK_DTYPE = torch.float16"),
        ("        # Benchmark each communicator", '        communicators = [c for c in communicators if c[0] in ("ca_1stage", "pynccl")]'),
        ("        results.update(\n            benchmark.benchmark_ag_rs(\n"
         "                sequence_length=seq_len,\n                num_warmup=args.num_warmup,\n"
         "                num_trials=args.num_trials,\n            )\n        )", ""),
    )
    for old, new in replacements:
        if text.count(old) != 1:
            raise ValueError(f"Upstream benchmark structure differs at {old[:48]}")
        text = text.replace(old, new)
    compile(text, "benchmark_device_communicators.py", "exec")
    return text


def run(out, source=None):
    if STATE.exists():
        raise RuntimeError("Finish the active server workload before timing collectives")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "topology.txt").open("w") as log:
        for args in (["topo", "-m"], ["topo", "-p2p", "r"], ["topo", "-p2p", "w"]):
            subprocess.run(["nvidia-smi", *args], stdout=log, stderr=subprocess.STDOUT, timeout=30)
    if source is None:
        with urlopen(URL, timeout=30) as response:
            raw = response.read()
    else:
        raw = source.read_bytes()
    benchmark = out / "benchmark_device_communicators.py"
    benchmark.write_text(adapt(raw))
    result = out / "timings.json"
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
           str(benchmark), "--sequence-lengths", *map(str, SIZES), "--num-warmup", "10",
           "--num-trials", "100", "--output-json", str(result)]
    with (out / "bench.log").open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            if proc.wait(timeout=300):
                raise RuntimeError(f"Collective benchmark failed, see {log.name}")
        except subprocess.TimeoutExpired:
            terminate(proc.pid)
            proc.wait()
            raise
    measurements = json.loads(result.read_text())
    if measurements["world_size"] != 2 or measurements["hidden_size"] != 4096 or measurements["dtype"] != "torch.float16":
        raise ValueError("Benchmark configuration differs from FP16 Qwen3-8B TP2")
    for size in SIZES:
        row = measurements["results"][str(size)]["timings"]
        if not all(row.get(backend, 0) > 0 for backend in ("ca_1stage", "pynccl")):
            raise ValueError(f"Missing CUDA graph measurement for {size} tokens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local copy of the pinned upstream benchmark")
    parser.add_argument("--out", type=Path, default=WORK / "results/collectives")
    args = parser.parse_args()
    run(args.out, args.source)
