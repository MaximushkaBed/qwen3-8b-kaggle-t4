"""Overlap verification of the mounted checkpoints with package installation."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from weights import download, find_mirror, resolve_attention_awq

WHEEL_MANIFEST_SHA256 = "ca996c61bc78b78d38dd2d7c773ae9f4fdad77042f2384128c0dbbffbe406d1f"


def install_with_uv(workdir):
    # Count the installer bootstrap in cold preparation. Select the same Python
    # that the notebook will use for vLLM and keep uv's cache worker-local.
    installer = workdir / "uv-bootstrap"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                    "--target", installer, "uv==0.12.0"], stdout=sys.stderr, check=True)
    subprocess.run([installer / "bin/uv", "pip", "install", "--python", sys.executable,
                    "--cache-dir", workdir / "uv-cache", "vllm==0.34.0"], stdout=sys.stderr, check=True)


def install_runtime(manifest):
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    requirement = "vllm==0.34.0"
    if manifest and hashlib.sha256(manifest.read_bytes()).hexdigest() == WHEEL_MANIFEST_SHA256:
        print("Installing vLLM from the verified Kaggle wheel cache", file=sys.stderr, flush=True)
        local = subprocess.run([*pip, "--no-index", "--find-links", str(manifest.parent), requirement],
                               stdout=sys.stderr)
        if local.returncode == 0:
            return
    if os.environ.get("QWEN_PUBLIC_INSTALLER") == "uv":
        try:
            with tempfile.TemporaryDirectory(prefix="qwen-uv-") as directory:
                install_with_uv(Path(directory))
            return
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"uv installation failed, trying pip: {exc}", file=sys.stderr, flush=True)
    subprocess.run([*pip, requirement], stdout=sys.stderr, check=True)


def prepare(manifest, repo, revision, draft):
    checkpoints = [(repo, revision)] if repo else []
    if draft:
        spec = json.loads(Path(__file__).with_name(f"{draft}-files.json").read_text())
        checkpoints.append((spec["repo"], spec["revision"]))
    # Only stdlib code runs on the background thread while pip changes the environment.
    with ThreadPoolExecutor(max_workers=1) as pool:
        checked = [pool.submit(find_mirror, *source) for source in checkpoints]
        install_runtime(manifest)
        mirrors = [f.result() for f in checked]
    paths = []
    if not repo:
        paths.append(resolve_attention_awq())
    for (name, ref), (mounted, patterns) in zip(checkpoints, mirrors):
        paths.append(mounted or download(name, ref, patterns))
    return paths


if __name__ == "__main__":
    wheels, repo, revision, draft = sys.argv[1:]
    for path in prepare(Path(wheels) if wheels else None, repo, revision, draft):
        print(path)
