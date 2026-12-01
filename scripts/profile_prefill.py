"""Profile synthetic long-input and decode requests on the opt-in EAGLE3 profiling server."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import random
from urllib.request import Request, urlopen

TRACE_DIR = Path("/kaggle/working/results/device-traces")


def post(path, body):
    req = Request("http://127.0.0.1:8000" + path, data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=240) as response:
        data = response.read()
    return json.loads(data) if data else None


def completion(seed, input_tokens, output_tokens):
    rng = random.Random(seed)
    result = post("/v1/completions", {
        "model": "qwen3-8b", "prompt": [rng.randint(1000, 40000) for _ in range(input_tokens)],
        "ignore_eos": True, "temperature": 0, "max_tokens": output_tokens})
    if result["usage"]["completion_tokens"] != output_tokens:
        raise ValueError(f"Unexpected completion length for request {seed}")


def classify(name):
    name = name.lower()
    if any(token in name for token in ("nccl", "allreduce", "all_reduce", "allgather", "all_gather")):
        return "communication"
    if any(token in name for token in ("attention", "attn", "paged_prefill")):
        return "attention"
    if any(token in name for token in ("gemm", "gemv", "matmul", "cutlass", "hgemm", "marlin")):
        return "matrix_multiply"
    return "other"


def summarize(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as source:
        data = json.load(source)
    names = Counter()
    categories = Counter()
    for e in data["traceEvents"]:
        if e.get("cat", "").lower() != "kernel" or e.get("ph") != "X":
            continue
        name, duration = e["name"], e["dur"]
        names[name] += duration
        categories[classify(name)] += duration
    total = sum(categories.values())
    return {"file": path.name, "kernel_duration_us_sum": total,
            "kernel_time_share": {key: val / total for key, val in categories.items()},
            "top_kernels_us": names.most_common(20)}


def capture(label, seqs):
    before = set(TRACE_DIR.rglob("*.pt.trace.json*"))
    post("/start_profile", {"profile_prefix": label})
    try:
        with ThreadPoolExecutor(max_workers=len(seqs)) as pool:
            list(pool.map(lambda args: completion(*args), seqs))
    finally:
        post("/stop_profile", {})
    traces = sorted(set(TRACE_DIR.rglob("*.pt.trace.json*")) - before)
    rows = [summarize(p) for p in traces]
    if not any(r["kernel_duration_us_sum"] for r in rows):
        raise RuntimeError(f"No CUDA kernel events in {label} traces: {traces}")
    return rows


if __name__ == "__main__":
    completion(0, 129, 2)
    output = TRACE_DIR.parent / "prefill-attribution.json"
    report = {"method": "Synthetic random token IDs with unique prefixes. Categories use kernel names. "
              "The denominator sums device event durations in each worker trace, including overlapping kernels.",
              "prefill": capture("long-input", [(i, 3500, 1) for i in range(10, 14)])}
    output.write_text(json.dumps(report, indent=2))
    report["decode"] = capture("single-client", [(20, 128, 64)])
    output.write_text(json.dumps(report, indent=2))
    for name in ("prefill", "decode"):
        print(name, [r["kernel_time_share"] for r in report[name]], flush=True)
