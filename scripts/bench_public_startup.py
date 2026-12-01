"""Compare sequential and overlapped public GPTQ8 startup on separate, fresh Kaggle workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import venv

from prepare import install_runtime

HERE = Path(__file__).resolve().parent
MANIFESTS = ("gptq8-files.json", "eagle3-files.json")


def fetch():
    from huggingface_hub import snapshot_download

    snapshots = []
    for name in MANIFESTS:
        spec = json.loads((HERE / name).read_text())
        path = snapshot_download(spec["repo"], revision=spec["revision"], token=False,
                                 allow_patterns=list(spec["files"]))
        snapshots.append(path)
    return snapshots


def timed(call, *args):
    start = time.monotonic()
    value = call(*args)
    return value, (start, time.monotonic())


def isolated_fetch(workdir):
    # The runtime installer replaces site-packages while the downloads are in flight.
    # A separate interpreter keeps the Hub client and its dependencies stable.
    downloader = workdir / "downloader"
    venv.EnvBuilder(with_pip=False).create(downloader)
    python = downloader / "bin/python"
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    subprocess.run([sys.executable, "-m", "pip", "--python", python, "install", "-q",
                    "huggingface_hub==2.5.0", "hf-xet==1.7.0"],
                   env=env, check=True)
    return child_fetch(python, env)


def install_with_uv(workdir):
    # Count the installer bootstrap in cold preparation. Select the same Python
    # that the notebook will use for vLLM and keep uv's cache worker-local.
    installer = workdir / "uv-bootstrap"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                    "--target", installer, "uv==0.12.0"], check=True)
    subprocess.run([installer / "bin/uv", "pip", "install", "--python", sys.executable,
                    "--cache-dir", workdir / "uv-cache", "vllm==0.34.0"], check=True)


def child_fetch(python, env):
    output = subprocess.check_output([python, HERE / "bench_public_startup.py", "--fetch"], env=env, text=True)
    return json.loads(output)


def verify(paths):
    result = {}
    if len(paths) != len(MANIFESTS):
        raise ValueError("Missing checkpoint")
    for name, folder in zip(MANIFESTS, paths):
        spec = json.loads((HERE / name).read_text())
        size = 0
        for filename, entry in spec["files"].items():
            path = Path(folder) / filename
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if path.stat().st_size != entry["bytes"] or digest != entry["sha256"]:
                raise ValueError(f"Unexpected contents in {name}/{filename}")
            size += entry["bytes"]
        result[spec["repo"]] = size
    return result


def measure(mode):
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="gptq-boot-") as temp:
        temp = Path(temp)
        # Use fresh caches and prevent authentication through stored account defaults.
        os.environ.update(HF_HOME=str(temp/"hub"), HF_HUB_CACHE=str(temp/"hub"/"snapshots"),
                          HF_XET_CACHE=str(temp/"hub"/"xet"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                          PIP_CACHE_DIR=str(temp/"pip"))
        if mode == "overlap":
            with ThreadPoolExecutor(max_workers=1) as pool:
                download = pool.submit(timed, isolated_fetch, temp)
                _, install_span = timed(install_runtime, None)
                paths, fetch_span = download.result()
        else:
            if mode == "uv":
                _, install_span = timed(install_with_uv, temp)
            else:
                _, install_span = timed(install_runtime, None)
            paths, fetch_span = timed(child_fetch, sys.executable, os.environ)
        prepared = time.monotonic() - start
        verified, verify_span = timed(verify, paths)
        elapsed = lambda span: round(span[1] - span[0], 3)
        return dict(mode=mode, seconds_to_prepare=round(prepared, 3),
                    install_seconds=elapsed(install_span), fetch_seconds=elapsed(fetch_span),
                    overlap_seconds=round(max(0, min(install_span[1], fetch_span[1])
                                               - max(install_span[0], fetch_span[0])), 3),
                    verify_seconds=elapsed(verify_span), verified_bytes=verified,
                    runtime_versions={k: importlib.metadata.version(k)
                                      for k in ("vllm", "torch", "triton", "transformers", "tokenizers",
                                                "safetensors", "huggingface_hub", "hf-xet")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--mode", choices=("serial", "overlap", "uv"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.fetch:
        print(json.dumps(fetch()))
    else:
        if not args.mode or not args.out:
            parser.error("specify --mode and --out")
        result = measure(args.mode)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(result, flush=True)
