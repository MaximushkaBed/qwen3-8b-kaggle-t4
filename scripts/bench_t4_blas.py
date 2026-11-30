"""A/B test PyTorch FP16 linear projections using cuBLAS and cuBLASLt on both T4s."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess

import torch
import torch.nn.functional as F

# Output and input columns for one TP2 rank. EAGLE3 also joins three auxiliary states in fc.
SHAPES = {"qkv": (3072, 4096), "attn_out": (4096, 2048), "gate_up": (12288, 4096),
          "down": (4096, 6144), "target_lm_head": (75968, 4096), "draft_lm_head": (16000, 4096),
          "draft_fc": (4096, 12288)}
ROWS = (1, 2, 4, 8, 16, 32, 64, 128)
BACKENDS = ("cublas", "cublaslt")


def timing(x, w, out):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(8):
        torch.mm(x, w.T, out=out)
    end.record()
    end.synchronize()
    return 1000 * start.elapsed_time(end) / 8


def kernel_names(x, w):
    from torch.profiler import profile, ProfilerActivity

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as capture:
        F.linear(x, w)
        torch.cuda.synchronize()
    return sorted({event.name for event in capture.events() if event.device_type == torch.autograd.DeviceType.CUDA})


def one_shape(shape, device, rank, probe_kernels=False):
    n, k = shape
    w = torch.randn((n, k), dtype=torch.float16, device=device).mul_(k ** -0.5)
    result = {}
    for m in ROWS:
        x = torch.randn((m, k), dtype=w.dtype, device=device)
        out = torch.empty((m, n), dtype=w.dtype, device=device)
        timings = {b: [] for b in BACKENDS}
        reference = x.float() @ w[:64].float().T
        checks = {}
        for b in BACKENDS:
            torch.backends.cuda.preferred_blas_library(b)
            # Confirm mm(out=...) follows the normal F.linear results for this shape.
            expected = F.linear(x, w)
            for _ in range(3):
                torch.mm(x, w.T, out=out)
            checks[b] = {"linear_equals_timed_mm": torch.equal(out, expected),
                         "finite": bool(torch.isfinite(expected).all()),
                         "max_abs_vs_fp32_first64": (out[:, :64].float() - reference).abs().max().item()}
            if not checks[b]["linear_equals_timed_mm"] or not checks[b]["finite"]:
                raise RuntimeError(f"Invalid timed operation for {shape}, M={m}, {b}: {checks[b]}")
            if probe_kernels and m in (4, 128):
                checks[b]["kernels"] = kernel_names(x, w)
        for rep in range(10):
            sequence = BACKENDS if (rep + rank) % 2 == 0 else BACKENDS[::-1]
            for b in sequence:
                torch.backends.cuda.preferred_blas_library(b)
                timings[b].append(timing(x, w, out))
        result[m] = {"median_us": {b: median(v) for b, v in timings.items()}, "samples_us": timings,
                     "checks": checks}
    return result


def run(out):
    if torch.cuda.device_count() != 2 or any(torch.cuda.get_device_capability(i) != (7, 5) for i in range(2)):
        raise RuntimeError("This trial requires two SM75 GPUs")
    report = {"torch": torch.__version__, "cuda": torch.version.cuda, "devices": [], "shapes": SHAPES,
              "method": "FP16 mm before and after switching BLAS preference. Each sample times eight calls with CUDA events. Order alternates within each pair."}
    for rank in range(2):
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
        torch.manual_seed(4219)
        row = {"gpu": torch.cuda.get_device_name(device), "projections": {}}
        report["devices"].append(row)
        for name, shape in SHAPES.items():
            row["projections"][name] = one_shape(shape, device, rank, probe_kernels=name == "gate_up")
            out.write_text(json.dumps(report, indent=2))
            print(rank, name, flush=True)
        row["clocks"] = subprocess.check_output(["nvidia-smi", "-i", str(rank),
            "--query-gpu=pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw", "--format=csv"], text=True)
    out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
