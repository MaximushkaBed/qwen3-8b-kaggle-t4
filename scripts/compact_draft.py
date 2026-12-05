"""Thin the pinned EAGLE3 proposal head using only its released weights and tokenizer."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import torch


def target_ids(weights):
    offsets = weights["d2t"]
    ids = torch.arange(offsets.numel()) + offsets
    mask = weights["t2d"]
    if not torch.equal(torch.where(mask)[0], ids):
        raise ValueError("Expected the original ordered draft-to-target vocabulary mapping")
    return ids


def vocabulary_rows(ids, size, special_ids, ranked_target_ids=None):
    if not 0 < size <= len(ids):
        raise ValueError("Invalid draft vocabulary size")
    keep = torch.isin(ids, torch.tensor(special_ids, dtype=torch.long))
    if keep.sum().item() > size:
        raise ValueError("Vocabulary too small for special tokens")
    remaining = torch.where(~keep)[0]
    if ranked_target_ids is not None:
        if len(set(ranked_target_ids)) != len(ranked_target_ids):
            raise ValueError("Duplicate target token in calibration ranking")
        priority = {token: i for i, token in enumerate(ranked_target_ids)}
        remaining = torch.tensor(sorted(remaining.tolist(), key=lambda j: priority.get(int(ids[j]), len(priority))),
                                 dtype=torch.long)
    # Unranked entries retain their original tokenizer order.
    keep[remaining[:size - int(keep.sum())]] = True
    return torch.where(keep)[0]


def neuron_order(weights):
    def rms(key, dim):
        matrix = weights["layers.0.mlp." + key + "_proj.weight"]
        return torch.linalg.vector_norm(matrix, dim=dim, dtype=torch.float32) / matrix.shape[dim] ** 0.5

    importance = rms("gate", 1) * rms("up", 1) * rms("down", 0)
    return torch.argsort(importance, descending=True, stable=True)


def mlp_rows(weights, indices):
    prefix = "layers.0.mlp."
    return {prefix + name + "_proj.weight": weights[prefix + name + "_proj.weight"].index_select(dim, indices)
            for name, dim in (("up", 0), ("gate", 0), ("down", 1))}


def build(source, dest, vocab, width, tokenizer_path, ranking=None):
    from safetensors.torch import load_file, save_file
    from transformers import AutoTokenizer
    from weights import matches

    manifest = json.loads(Path(__file__).with_name("eagle3-files.json").read_text())
    if not matches(source, manifest["files"]):
        raise ValueError("The EAGLE3 source differs from the pinned public checkpoint")
    config = json.loads((source / "config.json").read_text())
    original = load_file(str(source / "model.safetensors"))
    ids = target_ids(original)
    original_width = config["transformer_layer_config"]["intermediate_size"]
    if not 0 < width <= original_width or width % 128 or vocab % 128:
        raise ValueError("Use positive TP2-aligned widths and vocabulary sizes in multiples of 128")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    priorities = None if ranking is None else json.loads(ranking.read_text())["ranked_target_ids"]
    rows = vocabulary_rows(ids, vocab, tokenizer.all_special_ids, priorities)
    result = dict(original)
    if width < original_width:
        neurons = neuron_order(original)[:width].sort().values
        result.update(mlp_rows(original, neurons))
    result["lm_head.weight"] = original["lm_head.weight"][rows]
    result["d2t"] = ids[rows] - torch.arange(vocab)
    result["t2d"] = torch.zeros_like(original["t2d"])
    result["t2d"][ids[rows]] = True
    if not torch.equal(target_ids(result), ids[rows]):
        raise ValueError("Draft token mapping failed round-trip verification")
    config["draft_vocab_size"] = vocab
    config["transformer_layer_config"]["intermediate_size"] = width
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "head"
        staged.mkdir()
        for name in ("generation_config.json", "eagle3.py"):
            shutil.copyfile(source / name, staged / name)
        (staged / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        save_file(result, str(staged / "model.safetensors"), metadata={"format": "pt"})
        staged.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--vocab", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--ranking", type=Path, help="Token frequencies produced by rank_draft_vocab.py")
    args = parser.parse_args()
    build(args.source, args.out, args.vocab, args.width, args.tokenizer, args.ranking)
