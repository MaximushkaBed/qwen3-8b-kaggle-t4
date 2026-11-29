"""Resolve a pinned checkpoint, verifying the public Kaggle AWQ mirror when mounted."""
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
    manifest = json.loads(Path(__file__).with_name("awq-files.json").read_text())
    if (repo, revision) == (manifest["repo"], manifest["revision"]):
        for mount in (Path("/kaggle/input/datasets/raufrahim"), Path("/kaggle/input")):
            folder = mount / "qwen3-8b-awq" / "Qwen3-8B-AWQ"
            if folder.is_dir() and matches(folder, manifest["files"]):
                print("Using verified Kaggle AWQ checkpoint", file=sys.stderr, flush=True)
                return str(folder)
    from huggingface_hub import snapshot_download
    local = "/tmp/models/Qwen3-8B" if repo == "Qwen/Qwen3-8B" else None
    return snapshot_download(repo, revision=revision, local_dir=local,
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*"])


if __name__ == "__main__":
    print(resolve(sys.argv[1], sys.argv[2]))
