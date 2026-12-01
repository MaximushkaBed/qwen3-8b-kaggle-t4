import json
from pathlib import Path
import sys

from safetensors.torch import load_file, save_file
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_mixed_gptq import INDEX, build


def test_gate_up_checkpoint_rebuild_is_independent_of_cache_paths(tmp_path):
    sources = {4: tmp_path / "a", 8: tmp_path / "z"}
    suffixes = ("qweight", "qzeros", "scales", "g_idx")
    projections = ("mlp.up_proj", "mlp.gate_proj", "mlp.down_proj", "self_attn.q_proj")
    expected_bits = {"lm_head.weight": 8}
    for projection in projections:
        bits = 4 if projection in ("mlp.up_proj", "mlp.gate_proj") else 8
        for suffix in suffixes:
            expected_bits[f"model.layers.0.{projection}.{suffix}"] = bits

    for bits, folder in sources.items():
        folder.mkdir()
        weights = {name: torch.tensor(bits) for name in expected_bits}
        save_file(weights, folder / "model.safetensors")
        (folder / INDEX).write_text(json.dumps({"weight_map": dict.fromkeys(weights, "model.safetensors")}))
        (folder / "config.json").write_text(json.dumps({"num_hidden_layers": 1, "quantization_config": {"bits": bits}}))
        for name in ("added_tokens.json", "chat_template.jinja", "generation_config.json", "merges.txt",
                     "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"):
            (folder / name).write_text(str(bits))

    first = tmp_path / "first"
    build(sources, first, "w4_gate_up")
    mapping = json.loads((first / INDEX).read_text())["weight_map"]
    shards = {name: load_file(first / name) for name in set(mapping.values())}
    assert {name: shards[shard][name].item() for name, shard in mapping.items()} == expected_bits
    assert (first / "tokenizer.json").read_text() == "8"
    moved = tmp_path / "zz"
    sources[4].rename(moved)
    sources[4] = moved
    second = tmp_path / "second"
    build(sources, second, "w4_gate_up")
    assert (second / "manifest.json").read_bytes() == (first / "manifest.json").read_bytes()
