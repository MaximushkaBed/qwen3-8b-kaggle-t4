"""Measure native tensor-core projection with exact packed BF16 weights on T4."""
import argparse
import json
import hashlib
import re
import sys
from pathlib import Path

import numpy as np


def fragment_order(words):
    """Serialize 8 output channels x 16 input channels into 32 four-word B fragments."""
    n, k = words.shape
    if n % 8 or k % 16:
        raise ValueError("Native tiling requires N divisible by 8 and K by 16")
    # Before transpose: n_tile, n_lane, k_tile, k_half, lane_in_group, adjacent.
    tiles = words.reshape(n // 8, 8, k // 16, 2, 4, 2).transpose(0, 2, 1, 4, 3, 5)
    return np.ascontiguousarray(tiles).reshape(-1, 128)


def check_layout():
    from probe_lossless_storage import encode, decode

    rng = np.random.default_rng(437)
    w = rng.integers(0, 65536, size=(24, 112), dtype=np.uint16)
    w[:8, :16] = 0
    w[8:16, :16] = np.uint16(0x3f80) + rng.integers(0, 64, size=(8, 16), dtype=np.uint16)
    w[:8, 16:32] = np.resize(np.array([0, 0x8000, 0x7f80, 0xbf80, 0x0001, 0x4100], np.uint16), (8, 16))
    tiled = fragment_order(w)
    packed = encode(tiled, 0)
    restored = decode(*packed, 0).reshape(3, 7, 32, 4)
    for nt in range(3):
        for kt in range(7):
            for lane in range(32):
                channels = 16 * kt + (lane % 4) * 2 + np.array([0, 1, 8, 9])
                np.testing.assert_array_equal(restored[nt, kt, lane], w[8 * nt + lane // 4, channels])
    # Exercise the same register loads/stores as the CUDA kernel against the independent PTX lane model.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins/t4_tensor_attention/tests"))
    from kernel_model import mma1688
    x = rng.integers(-4, 5, size=(19, 112)).astype(np.float16)
    weights = rng.integers(-4, 5, size=(24, 112)).astype(np.float16)
    fragments = fragment_order(weights).reshape(3, 7, 32, 4)
    lanes = np.arange(32)
    group, pair = lanes // 4, lanes % 4
    for split in (1, 4):
        y = np.empty((19, 24), dtype=np.float32)
        for r0 in (0, 16):
            local = np.zeros((16, 112), dtype=np.float16)
            m = min(16, len(x)-r0)
            local[:m] = x[r0:r0+m]
            for nt in range(3):
                partial = np.zeros((split, 32, 4), dtype=np.float32)
                for kt in range(7):
                    for half in range(2):
                        aligned = 16*kt + 8*half + 2*pair
                        a = np.stack([np.stack([local[group+off, aligned], local[group+off, aligned+1]], axis=1)
                                      for off in (0, 8)], axis=1)
                        b = fragments[nt, kt, :, 2*half:2*half+2]
                        partial[kt % split] = mma1688(partial[kt % split], a, b)
                registers = partial.sum(axis=0)
                for idx in range(4):
                    rows = group + 8*(idx//2)
                    valid = rows < m
                    y[r0+rows[valid], 8*nt+2*pair[valid]+idx%2] = registers[valid, idx]
        np.testing.assert_array_equal(y, x.astype(np.float32) @ weights.astype(np.float32).T)


def compile_check(out):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins/t4_tensor_attention"))
    from qwen_t4_tensor_attention import build
    source = Path(__file__).with_name("sm75") / "packed_projection.cu"
    lib, _ = build.load_nvrtc()
    cubin, log = build.compile_source(source, build.BASE_OPTIONS, lib)
    parts = re.split(r"Compiling entry function '([^']+)'", log)[1:]
    resources = {name: build.parse_ptxas(section) for name, section in zip(parts[::2], parts[1::2])}
    if set(resources) != {"dense1", "dense4", "packed1", "packed4"}:
        raise RuntimeError(log)
    sass = build.sass_histogram(cubin)
    if sass is not None and not any(op.startswith("HMMA.1688.F32") for op in sass):
        raise RuntimeError(f"Expected native Turing FP32-accumulate tensor instructions: {sass}")
    report = {"nvrtc": build.nvrtc_version(lib), "options": build.BASE_OPTIONS, "sass": sass,
              "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "cubin_sha256": hashlib.sha256(cubin).hexdigest(), "resources": resources}
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def benchmark(out):
    import cupy as cp
    from safetensors import safe_open
    import torch
    from bench_packed_batch import build_fused, FUSED, tensor_name, batch_reference, score
    from bench_packed_linear import INDEX, Packed, locate, timed

    if torch.cuda.get_device_capability() != (7, 5):
        raise RuntimeError("Expected SM75")
    names = [tensor_name(part, 18) for parts in FUSED.values() for part, _ in parts]
    folder, provenance = locate(names, None)
    files = json.loads((folder / INDEX).read_text())["weight_map"]
    def get(name):
        with safe_open(str(folder / files[name]), framework="pt") as handle:
            return handle.get_tensor(name)
    source = Path(__file__).with_name("sm75") / "packed_projection.cu"
    module = cp.RawModule(code=source.read_text(), options=("--std=c++17",))
    kernels = {name: module.get_function(name) for name in ("packed1", "packed4", "dense1", "dense4")}
    report = {"source": provenance, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
              "resources": {k: fn.attributes for k, fn in kernels.items()}, "projections": {}}
    for name in ("gate_up_proj", "qkv_proj", "down_proj"):
        weights, _ = build_fused(get, name, 18)
        n, k = weights.shape
        if weights.dtype != torch.bfloat16:
            raise ValueError("Expected original BF16 model parameters")
        words = fragment_order(weights.view(torch.int16).numpy().view(np.uint16))
        packed = Packed(words)
        w16 = weights.cuda().half()
        dense = torch.from_numpy(words.view(np.int16)).view(torch.bfloat16).half().cuda()
        arrays = [cp.from_dlpack(dense), *(cp.asarray(v) for v in (packed.desc, packed.sm, packed.nib, packed.high))]
        row = {"shape": [n, k], "original_bytes": weights.numel()*2, "packed_bytes": packed.nbytes, "batches": {}}
        report["projections"][name] = row
        for m in (1, 2, 4, 8, 16, 32):
            torch.manual_seed(105+m)
            x = torch.randn((m, k), device="cuda", dtype=torch.float16)
            y = torch.empty((m, n), device="cuda", dtype=x.dtype)
            args = (cp.from_dlpack(x), *arrays, cp.from_dlpack(y), np.int32(m), np.int32(n), np.int32(k))
            variants = {"torch": lambda: torch.mm(x, w16.T, out=y)}
            for key, entry in kernels.items():
                threads = 32 * int(key[-1])
                variants[key] = lambda f=entry, t=threads: f((n//8, (m+15)//16), (t,), args)
            with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
                snapshots = {}
                for key, invoke in variants.items():
                    invoke()
                    snapshots[key] = y.clone()
                for split in (1, 4):
                    if not torch.equal(snapshots[f"packed{split}"].view(torch.int16), snapshots[f"dense{split}"].view(torch.int16)):
                        raise ValueError(f"FP16 reconstruction differs for {name}, M={m}, split={split}")
                # Check every element against the independent FP64 reference.
                ref, mag = batch_reference(w16, x)
                checks = {key: score(yhat, ref, mag, k) for key, yhat in snapshots.items()}
                if not all(v["within_fp32_accumulation_bound"] for v in checks.values()):
                    raise ValueError(f"Projection exceeds error bound: {name}, M={m}, {checks}")
                row["batches"][m] = {"checks": checks, "timing": timed(variants, 4, 8, 10)}
            out.write_text(json.dumps(report, indent=2))
        print(name, n, k, packed.nbytes, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-layout", action="store_true")
    parser.add_argument("--compile-check", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    check_layout()
    if args.compile_check:
        compile_check(args.compile_check)
    if args.out:
        benchmark(args.out)
    elif not args.check_layout and not args.compile_check:
        parser.error("Choose --check-layout or --out")
