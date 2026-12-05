import json
import hashlib
import re
from pathlib import Path
import sys

from safetensors.torch import load_file, save_file
import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_mixed_gptq import INDEX, build, override, selection
from check_mixed_gptq_runtime import check_ranks
from mixed_gptq import RESTORED_LAYERS
from weights import find_mirror


def test_mounted_checkpoint_requires_matching_manifest_and_file_contents(tmp_path):
    payload = tmp_path / 'config.json'
    payload.write_bytes(b'{}')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'config.json': {'bytes': 2, 'sha256': hashlib.sha256(b'{}').hexdigest()}}))
    revision = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert find_mirror(str(tmp_path), revision) == (str(tmp_path), ['config.json'])
    with pytest.raises(ValueError, match='manifest differs'):
        find_mirror(str(tmp_path), 'unrelated')
    payload.write_bytes(b'[]')
    with pytest.raises(ValueError, match='files differ'):
        find_mirror(str(tmp_path), revision)


def test_layer_overrides_agree_with_packed_tensors_and_fused_gate_up():
    for variant, restored in RESTORED_LAYERS.items():
        (rule, config), = override(variant).items()
        assert config == {'bits': 4}
        for layer in range(36):
            prefix = f'model.layers.{layer}.mlp.'
            for projection in ('gate_proj', 'up_proj', 'gate_up_proj', 'down_proj'):
                use_four = layer not in restored and projection != 'down_proj'
                assert bool(re.fullmatch(rule[2:], prefix + projection)) == use_four
                if projection != 'gate_up_proj':
                    for suffix in ('qweight', 'qzeros', 'scales', 'g_idx'):
                        assert selection(variant, prefix + projection + '.' + suffix) == (4 if use_four else 8)


def test_worker_inspection_rejects_equal_counts_in_the_wrong_layers():
    def row(name, bits, indices):
        return dict(name=name, bits=bits, kernel='MarlinLinearKernel', layers=len(indices), layer_ids=list(indices))
    rows = [row(name, 8, range(36)) for name in ('qkv_proj', 'o_proj', 'down_proj')]
    rows.extend([row('gate_up_proj', 8, range(12)), row('gate_up_proj', 4, range(12, 36))])
    reports = [dict(rank=rank, projections=rows) for rank in (0, 1)]
    check_ranks(reports, 'w8_first12')
    rows[-1]['layer_ids'][0] = 0
    with pytest.raises(ValueError, match='Unexpected runtime projection'):
        check_ranks(reports, 'w8_first12')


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
    manifest = (first / "manifest.json").read_bytes()
    expected = json.loads(manifest)
    build(sources, second, "w4_gate_up", expected_files=expected)
    assert (second / "manifest.json").read_bytes() == manifest
    expected['manifest.json'] = dict(bytes=len(manifest), sha256=hashlib.sha256(manifest).hexdigest())
    build(sources, tmp_path / 'with-pinned-manifest', "w4_gate_up", expected_files=expected)
    for name in ('manifest.json', next(iter(shards))):
        wrong = {**expected, name: {**expected[name], 'sha256': '0' * 64}}
        rejected = tmp_path / 'rejected'
        with pytest.raises(ValueError, match='does not match'):
            build(sources, rejected, "w4_gate_up", expected_files=wrong)
        assert not rejected.exists()


def test_gate_study_evaluates_lowest_error_layers_on_separate_text(monkeypatch, tmp_path):
    import probe_mixed_gptq as probe

    def fake_run(path, variants, **options):
        if options.get('rank_gate'):
            assert variants == ('w8',)
            return {'relative_gate_error': list(reversed(range(36)))}
        assert options['passages'] is probe.HOLDOUT
        for count in (6, 12, 18):
            assert options['gate_layers'][f'gate{count}'] == list(range(36 - count, 36))
        scores = {v: {'top1_matches': 100, 'next_token_nll': 2.0} for v in variants}
        scores['gate12']['next_token_nll'] = 2.02
        scores['gate18']['top1_matches'] = 96
        return {'results': scores, 'positions': 100}

    monkeypatch.setattr(probe, 'run', fake_run)
    output = tmp_path / 'report.json'
    probe.study_gate(output)
    assert json.loads(output.read_bytes())['quality_screen'] == {
        'gate6': True, 'gate12': False, 'gate18': False,
    }
