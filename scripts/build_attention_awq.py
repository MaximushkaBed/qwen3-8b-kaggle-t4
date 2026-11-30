"""Pack original Qwen3 attention and official AWQ MLPs into one static checkpoint."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

from safetensors import safe_open
from safetensors.torch import save_file

from weights import resolve

HERE = Path(__file__).resolve().parent
INDEX = "model.safetensors.index.json"


def mlp_parameter(name):
    # The AWQ per-channel scales can be folded into the norm feeding the MLP.
    return ".mlp." in name or ".post_attention_layernorm." in name


def write_model(original, awq, dest):
    dense_map = json.loads((original / INDEX).read_text())["weight_map"]
    awq_map = json.loads((awq / INDEX).read_text())["weight_map"]
    grouped = defaultdict(list)
    for folder, mapping in ((original, dense_map), (awq, awq_map)):
        for name, source in mapping.items():
            if mlp_parameter(name) == (folder == awq):
                grouped[folder / source].append(name)

    expected = set()
    for name in dense_map:
        if ".mlp." in name and name.endswith("_proj.weight"):
            expected.update(name.rsplit(".", 1)[0] + "." + kind for kind in ("qweight", "qzeros", "scales"))
        else:
            expected.add(name)
    selected = [name for group in grouped.values() for name in group]
    if set(selected) != expected or len(selected) != len(expected):
        raise ValueError("Source tensors do not match the requested Qwen3 mixed-precision layout")

    weight_map = {}
    total_bytes = 0
    for i, (path, names) in enumerate(grouped.items(), 1):
        shard = f"model-{i:05}-of-{len(grouped):05}.safetensors"
        with safe_open(path, framework="pt", device="cpu") as source:
            tensors = {name: source.get_tensor(name) for name in names}
            total_bytes += sum(t.numel() * t.element_size() for t in tensors.values())
            save_file(tensors, dest / shard, metadata={"format": "pt"})
            del tensors
        weight_map.update(dict.fromkeys(names, shard))
        print(shard, len(names), flush=True)
    (dest / INDEX).write_text(json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map},
                                        sort_keys=True, indent=2) + "\n")
    config = json.loads((original / "config.json").read_text())
    quant = json.loads((awq / "config.json").read_text())["quantization_config"]
    quant["modules_to_not_convert"] = ["self_attn", "lm_head"]
    config["quantization_config"] = quant
    (dest / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for name in json.loads((HERE / "fp16-files.json").read_text())["files"]:
        if name not in (INDEX, "config.json") and not name.endswith(".safetensors"):
            shutil.copyfile(original / name, dest / name)
    shutil.copyfile(HERE.parent / "third_party/qwen/LICENSE", dest / "LICENSE")
    return total_bytes, len(weight_map)


def build(out):
    start = time.monotonic()
    manifests = [json.loads((HERE / name).read_text()) for name in ("fp16-files.json", "awq-files.json")]
    sources = [Path(resolve(m["repo"], m["revision"])) for m in manifests]
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / out.name
        dest.mkdir()
        total_bytes, count = write_model(*sources, dest)
        origins = {m["repo"]: m["revision"] for m in manifests}
        (dest / "README.md").write_text(
            "# Qwen3-8B with original attention and AWQ MLPs\n\n"
            "Derived from the Qwen Team checkpoints below under Apache-2.0. "
            "All feed-forward projections and their input norms come from the AWQ release. "
            "All remaining tensors and tokenizer files come from the original release. "
            "This checkpoint uses the same fixed layer precision for every request.\n\n"
            + "".join(f"- https://huggingface.co/{repo}/tree/{rev}\n" for repo, rev in origins.items()))
        files = {}
        for p in sorted(dest.iterdir()):
            with p.open("rb") as stream:
                files[p.name] = dict(bytes=p.stat().st_size, sha256=hashlib.file_digest(stream, "sha256").hexdigest())
        report = dict(sources=origins, tensor_bytes=total_bytes, tensors=count, files=files,
                      preparation_seconds=time.monotonic()-start)
        dest.rename(out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    report = build(args.out)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(report["tensors"], "tensors,", report["tensor_bytes"], "bytes,", report["preparation_seconds"], "seconds")
