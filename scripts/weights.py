"""Resolve a pinned checkpoint and verify mounted mirrors before loading them."""
import hashlib
import json
from pathlib import Path
import sys


def matches(folder, files):
    for name, expected in files.items():
        path = folder / name
        if not path.is_file() or path.stat().st_size != expected["bytes"]:
            return False
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
                return False
    return True


def resolve(repo, revision):
    root = Path("/kaggle/input")
    mirrors = {
        "fp16-files.json": (root / "datasets/natmin322/qwen3-8b", root / "qwen3-8b"),
        "awq-files.json": (root / "datasets/raufrahim/qwen3-8b-awq/Qwen3-8B-AWQ",
                           root / "qwen3-8b-awq/Qwen3-8B-AWQ"),
        "eagle3-files.json": (root / "notebooks/wefffwe/qwen3-eagle3-weight-cache/eagle3",
                              root / "qwen3-eagle3-weight-cache/eagle3"),
        "gptq8-files.json": (root / "notebooks/wefffwe/qwen3-gptq8-weight-cache/gptq8",
                             root / "qwen3-gptq8-weight-cache/gptq8"),
        "w8a8-files.json": (root / "notebooks/wefffwe/qwen3-w8a8-weight-cache/w8a8",
                            root / "qwen3-w8a8-weight-cache/w8a8"),
    }
    patterns = ["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*"]
    for name, folders in mirrors.items():
        manifest = json.loads(Path(__file__).with_name(name).read_text())
        if (repo, revision) != (manifest["repo"], manifest["revision"]):
            continue
        patterns = list(manifest["files"])
        for folder in folders:
            if folder.is_dir() and matches(folder, manifest["files"]):
                print(f"Using verified Kaggle copy of {repo}", file=sys.stderr, flush=True)
                return str(folder)
    from huggingface_hub import snapshot_download
    local = "/tmp/models/Qwen3-8B" if repo == "Qwen/Qwen3-8B" else None
    return snapshot_download(repo, revision=revision, local_dir=local, allow_patterns=patterns)


if __name__ == "__main__":
    print(resolve(sys.argv[1], sys.argv[2]))
