"""Offline NVRTC build of ``kernel.cu`` into SM75 cubins (no GPU needed).

    python -m qwen_t4_tensor_attention.build            # (re)build + manifest
    python -m qwen_t4_tensor_attention.build --check    # rebuild in memory and
                                                        # require byte equality

Uses only ``libnvrtc.so.12`` via ctypes (pip ``nvidia-cuda-nvrtc-cu12`` or a CUDA
toolkit). The kernel is header-free, so no CUDA include directory is needed.
If Triton's bundled ``nvdisasm`` is present, the SASS opcode histogram is
recorded so a reader can see that both GEMMs run as ``HMMA.1688.F32`` and that
the operands come from ``LDSM``.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
SOURCE = PKG_DIR / "kernel.cu"
CUBIN_DIR = PKG_DIR / "cubin"
MANIFEST = CUBIN_DIR / "manifest.json"
KERNEL_NAME = "t4_paged_prefill_fwd"
ARCH = "sm_75"

# name -> compile-time macros. TOKEN_GROUPS*4 warps per CTA, BLOCK_Q = 16 * TG.
VARIANTS: dict[str, dict[str, int]] = {
    "tg2_n32": {"TOKEN_GROUPS": 2, "BLOCK_N": 32},  # 256 threads, BLOCK_Q 32
    "tg1_n32": {"TOKEN_GROUPS": 1, "BLOCK_N": 32},  # 128 threads, BLOCK_Q 16
    # BLOCK_N=64 was tried: 255 registers + 288 B local spills under NVRTC 12.8,
    # so it is not shipped.
}
DEFAULT_VARIANT = "tg2_n32"
BASE_OPTIONS = ("--gpu-architecture=" + ARCH, "--std=c++17", "--ptxas-options=-v")


def cubin_path(variant: str) -> Path:
    return CUBIN_DIR / f"{KERNEL_NAME}_{variant}.{ARCH}.cubin"


def source_sha256() -> str:
    return hashlib.sha256(SOURCE.read_bytes()).hexdigest()


def _candidate_nvrtc_paths():
    env = os.environ.get("QWEN_T4_NVRTC_LIB")
    if env:
        yield env
    try:
        import nvidia.cuda_nvrtc as pkg  # pip nvidia-cuda-nvrtc-cu12

        for base in pkg.__path__:
            yield from sorted(glob.glob(os.path.join(base, "lib", "libnvrtc.so*")))
    except ImportError:
        pass
    for base in ("/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"):
        yield from sorted(glob.glob(os.path.join(base, "libnvrtc.so*")))
    found = ctypes.util.find_library("nvrtc")
    if found:
        yield found


def load_nvrtc():
    errors = []
    for path in _candidate_nvrtc_paths():
        if "builtins" in os.path.basename(path) or ".alt." in os.path.basename(path):
            continue
        try:
            lib = ctypes.CDLL(path)
            lib.nvrtcGetErrorString.restype = ctypes.c_char_p
            return lib, path
        except OSError as exc:
            errors.append(f"{path}: {exc}")
    raise RuntimeError("libnvrtc not found; tried: " + "; ".join(errors or ["nothing"]))


def nvrtc_version(lib) -> str:
    major, minor = ctypes.c_int(), ctypes.c_int()
    lib.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
    return f"{major.value}.{minor.value}"


def variant_options(variant: str) -> list[str]:
    macros = VARIANTS[variant]
    return list(BASE_OPTIONS) + [f"-D{k}={v}" for k, v in sorted(macros.items())]


def compile_variant(variant: str, lib=None) -> tuple[bytes, str]:
    """Return (cubin, compile log) for one variant."""
    return compile_source(SOURCE, variant_options(variant), lib)


def compile_source(source: Path, options, lib=None) -> tuple[bytes, str]:
    """Compile one header-free CUDA source to a cubin without a device."""
    lib = lib or load_nvrtc()[0]
    src = source.read_bytes()
    prog = ctypes.c_void_p()

    def check(status, what):
        if status != 0:
            raise RuntimeError(f"{what}: {lib.nvrtcGetErrorString(status).decode()}")

    check(lib.nvrtcCreateProgram(ctypes.byref(prog), src, source.name.encode(), 0, None, None),
          "nvrtcCreateProgram")
    try:
        opts = [o.encode() for o in options]
        arr = (ctypes.c_char_p * len(opts))(*opts)
        status = lib.nvrtcCompileProgram(prog, len(opts), arr)
        size = ctypes.c_size_t()
        lib.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        buf = ctypes.create_string_buffer(size.value)
        lib.nvrtcGetProgramLog(prog, buf)
        log = buf.value.decode(errors="replace")
        if status != 0:
            raise RuntimeError(f"NVRTC compile of {source.name} failed:\n{log}")
        lib.nvrtcGetCUBINSize(prog, ctypes.byref(size))
        cubin = ctypes.create_string_buffer(size.value)
        check(lib.nvrtcGetCUBIN(prog, cubin), "nvrtcGetCUBIN")
        return cubin.raw, log
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))


def parse_ptxas(log: str) -> dict:
    out = {}
    m = re.search(r"Used (\d+) registers", log)
    if m:
        out["registers"] = int(m.group(1))
    m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", log)
    if m:
        out["stack_frame"], out["spill_stores"], out["spill_loads"] = map(int, m.groups())
    m = re.search(r"(\d+) bytes smem", log)
    if m:
        out["static_smem"] = int(m.group(1))
    return out


def _find_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    try:
        import triton

        cand = Path(triton.__file__).parent / "backends" / "nvidia" / "bin" / name
        if cand.exists():
            return str(cand)
    except ImportError:
        pass
    return None


def sass_histogram(cubin: bytes) -> dict | None:
    """Opcode counts of interest from nvdisasm, or None if the tool is missing."""
    tool = _find_tool("nvdisasm")
    if tool is None:
        return None
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(cubin)
        f.flush()
        text = subprocess.run([tool, "-c", f.name], check=True, capture_output=True,
                              text=True).stdout
    counts: dict[str, int] = {}
    for op in re.findall(r"\b(HMMA\.\S+|LDSM\.\S+|LDG\.\S+|STS\.\S+|MUFU\.EX2|LDL\S*|STL\S*)", text):
        op = op.rstrip(";,")
        counts[op] = counts.get(op, 0) + 1
    return dict(sorted(counts.items()))


def build(variants=None, out_dir: Path = CUBIN_DIR, write: bool = True) -> dict:
    lib, lib_path = load_nvrtc()
    manifest = {
        "kernel": KERNEL_NAME,
        "arch": ARCH,
        "source": SOURCE.name,
        "source_sha256": source_sha256(),
        "nvrtc_version": nvrtc_version(lib),
        "nvrtc_library": os.path.basename(lib_path),
        "variants": {},
    }
    for variant in variants or VARIANTS:
        cubin, log = compile_variant(variant, lib)
        entry = {
            "file": cubin_path(variant).name,
            "macros": VARIANTS[variant],
            "options": variant_options(variant),
            "cubin_sha256": hashlib.sha256(cubin).hexdigest(),
            "cubin_bytes": len(cubin),
            "threads": 32 * 4 * VARIANTS[variant]["TOKEN_GROUPS"],
            "block_q": 16 * VARIANTS[variant]["TOKEN_GROUPS"],
            "ptxas": parse_ptxas(log),
            # Drop the wall-clock line so the manifest itself is reproducible.
            "ptxas_log": [ln for ln in log.strip().splitlines() if "Compile time" not in ln],
            "sass": sass_histogram(cubin),
        }
        manifest["variants"][variant] = entry
        if write:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / entry["file"]).write_bytes(cubin)
    if write:
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def check_reproducible() -> int:
    """Rebuild in memory; fail unless every cubin matches the stored bytes."""
    stored = json.loads(MANIFEST.read_text())
    fresh = build(list(stored["variants"]), write=False)
    ok = stored["source_sha256"] == fresh["source_sha256"]
    print(f"source sha256 {'matches' if ok else 'DIFFERS from'} manifest")
    for name, entry in fresh["variants"].items():
        on_disk = hashlib.sha256(cubin_path(name).read_bytes()).hexdigest()
        same = on_disk == entry["cubin_sha256"] == stored["variants"][name]["cubin_sha256"]
        ok &= same
        print(f"{name}: {'identical' if same else 'DIFFERENT'} {entry['cubin_sha256'][:16]}")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="verify byte-reproducibility")
    ap.add_argument("--variant", action="append", choices=sorted(VARIANTS))
    args = ap.parse_args(argv)
    if args.check:
        return check_reproducible()
    manifest = build(args.variant)
    for name, entry in manifest["variants"].items():
        print(name, entry["ptxas"], entry["sass"])
    print(f"wrote {MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
