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


def find_mirror(repo, revision):
    if Path(repo).is_absolute():
        folder = Path(repo)
        manifest = (folder / 'manifest.json').read_bytes()
        if hashlib.sha256(manifest).hexdigest() != revision:
            raise ValueError('Mounted checkpoint manifest differs from the pinned revision')
        files = json.loads(manifest)
        if not files or not matches(folder, files):
            raise ValueError('Mounted checkpoint files differ from the pinned manifest')
        return str(folder), list(files)
    root = Path("/kaggle/input")
    mirrors = {
        "moe30b-files.json": (),
        "fp16-files.json": (root / "datasets/natmin322/qwen3-8b", root / "qwen3-8b"),
        "awq-files.json": (root / "datasets/raufrahim/qwen3-8b-awq/Qwen3-8B-AWQ",
                           root / "qwen3-8b-awq/Qwen3-8B-AWQ"),
        "eagle3-files.json": (root / "notebooks/wefffwe/qwen3-eagle3-weight-cache/eagle3",
                              root / "qwen3-eagle3-weight-cache/eagle3"),
        "dflash-files.json": (root / "notebooks/wefffwe/qwen3-dflash-weight-cache/dflash",
                              root / "qwen3-dflash-weight-cache/dflash"),
        "gptq8-files.json": (root / "notebooks/wefffwe/qwen3-gptq8-weight-cache/gptq8",
                             root / "qwen3-gptq8-weight-cache/gptq8"),
        "mixed-gate-files.json": (root / "notebooks/wefffwe/qwen3-mixed-gptq-target/w4_gate_up",
                                  root / "qwen3-mixed-gptq-target/w4_gate_up",
                                  root / "datasets/wefffwe/qwen3-mixed-gptq-target/w4_gate_up"),
        "restored-gate-files.json": (root / "notebooks/vladimir0804/qwen3-gptq-layer-restoration/restored-target",
                                     root / "qwen3-gptq-layer-restoration/restored-target"),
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
                return str(folder), patterns
    return None, patterns


def download(repo, revision, patterns):
    mixed_targets = {
        "wefffwe/qwen3-mixed-gptq-target": ("mixed-gate-files.json", "w4_gate_up"),
        "vladimir0804/qwen3-gptq-layer-restoration": ("restored-gate-files.json", "w8_first12"),
    }
    if repo in mixed_targets:
        from tempfile import mkdtemp
        from build_mixed_gptq import build
        from mixed_gptq import MODELS
        filename, variant = mixed_targets[repo]
        manifest = json.loads(Path(__file__).with_name(filename).read_text())
        if revision != manifest["revision"]:
            raise ValueError("Unknown mixed GPTQ checkpoint revision")
        sources = {bits: Path(resolve(*model)) for bits, model in MODELS.items()}
        folder = Path(mkdtemp(prefix="qwen-mixed-gptq-")) / variant
        build(sources, folder, variant, expected_files=manifest["files"])
        return str(folder)
    from huggingface_hub import snapshot_download
    local = {"Qwen/Qwen3-8B": "/tmp/models/Qwen3-8B",
             "Qwen/Qwen3-30B-A3B-GPTQ-Int4": "/tmp/models/Qwen3-30B-A3B-GPTQ-Int4"}.get(repo)
    return snapshot_download(repo, revision=revision, local_dir=local, allow_patterns=patterns)


def resolve(repo, revision):
    mounted, patterns = find_mirror(repo, revision)
    return mounted or download(repo, revision, patterns)


def resolve_attention_awq():
    from contextlib import redirect_stdout
    from tempfile import mkdtemp

    manifest = json.loads(Path(__file__).with_name("attention-awq-files.json").read_text())
    root = Path("/kaggle/input")
    for folder in (root / "datasets/wefffwe/qwen3-mlp-awq/attention-awq",
                   root / "qwen3-mlp-awq/attention-awq",
                   root / "notebooks/wefffwe/qwen3-mlp-awq-checkpoint/attention-awq",
                   root / "qwen3-mlp-awq-checkpoint/attention-awq"):
        if folder.is_dir() and matches(folder, manifest["files"]):
            print("Using verified Qwen3 checkpoint with original attention and AWQ MLPs", file=sys.stderr)
            return str(folder)

    if root.is_dir():
        try:
            import kagglehub
            with redirect_stdout(sys.stderr):
                downloaded = Path(kagglehub.dataset_download("wefffwe/qwen3-mlp-awq/versions/2"))
            folder = downloaded / "attention-awq"
            if matches(folder, manifest["files"]):
                return str(folder)
        except Exception as exc:
            print(f"Prepared Kaggle weights unavailable ({type(exc).__name__}), rebuilding", file=sys.stderr)

    from build_attention_awq import build
    folder = Path(mkdtemp(prefix="qwen-mlp-awq-")) / "attention-awq"
    with redirect_stdout(sys.stderr):
        report = build(folder)
    if (report["sources"], report["tensors"], report["tensor_bytes"]) != (
            manifest["sources"], manifest["tensors"], manifest["tensor_bytes"]):
        raise ValueError("Rebuilt checkpoint differs from the pinned source and layout")
    return str(folder)


if __name__ == "__main__":
    if sys.argv[1:] == ["--attention-awq"]:
        print(resolve_attention_awq())
    else:
        print(resolve(sys.argv[1], sys.argv[2]))
