"""Replay archived greedy disagreements with the same symmetric GPTQ8 checkpoint on CPU."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
CAPTURES = ROOT / 'experiments/short-decode-clean-v1'
read = lambda p: json.loads(p.read_text())


def dequantize(qweight, qzeros, scales, groups):
    # The pinned legacy GPTQ checkpoint stores four input-channel bytes per
    # int32 and (zero_point - 1) on the packed output axis.
    inputs, outputs = qweight.shape[0] * 4, qweight.shape[1]
    if (scales.shape != (inputs // 128, outputs) or qzeros.shape != (inputs // 128, outputs // 4)
            or not torch.equal(groups, torch.arange(inputs, dtype=groups.dtype) // 128)
            or not (qzeros == 0x7f7f7f7f).all()):
        raise ValueError('Unsupported GPTQ grouping or zero points')
    shifts = torch.tensor([0, 8, 16, 24], dtype=torch.int32)
    codes = ((qweight[:, None, :] >> shifts[None, :, None]) & 255).reshape(inputs, outputs)
    weights = (codes.float().reshape(-1, 128, outputs) - 128) * scales.float()[:, None, :]
    return weights.reshape(inputs, outputs).T.contiguous()


def prefixes():
    plain = CAPTURES / 'gptq8-tp-short-decode-tensor-attention'
    fast = CAPTURES / 'gptq8-tp-eagle3-short-decode-tensor-attention'
    cases = []
    for mode, fn, differences in [
            ('single', 'greedy-tokens.json', read(fast/'greedy-comparison.json')['mismatches']),
            ('batch', 'greedy-batch.json', read(fast/'batch-greedy-comparison.json')['speculative_vs_plain'])]:
        refs, observed = read(plain/fn), read(fast/fn)
        for d in differences:
            i, step = d['probe'], d['first_different_token']
            a, b = refs[i], observed[i]
            ids = a['prompt_token_ids'] + a['token_ids'][:step]
            assert b['prompt_token_ids'] + b['token_ids'][:step] == ids
            assert d['generated_ids'] == [a['token_ids'][step], b['token_ids'][step]]
            cases.append(dict(mode=mode, probe=i, step=step, ids=ids, alternatives=d['generated_ids']))
    return cases


def evaluate_layers(config, hidden, load_layer):
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding

    rotary = Qwen3RotaryEmbedding(config)
    positions = [torch.arange(h.shape[1])[None, :] for h in hidden]
    masks = [torch.full((1, 1, h.shape[1], h.shape[1]), float('-inf')).triu(1) for h in hidden]
    cos_sin = [rotary(h, pos) for h, pos in zip(hidden, positions)]
    for index in range(config.num_hidden_layers):
        with torch.device('meta'):
            layer = Qwen3DecoderLayer(config, index).eval()
        layer.load_state_dict(load_layer(index, layer), assign=True, strict=True)
        for i, x in enumerate(hidden):
            y = layer(x, attention_mask=masks[i], position_ids=positions[i], position_embeddings=cos_sin[i])
            hidden[i] = y[0] if isinstance(y, tuple) else y
        del layer
    return torch.cat([h[:, -1] for h in hidden])


@torch.inference_mode()
def check_forward():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(470)
    config = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=96,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    config._attn_implementation = 'eager'
    model = Qwen3ForCausalLM(config).eval()
    seqs = [torch.tensor([[3, 12, 5, 27]]), torch.tensor([[7, 9, 17, 2, 1, 4, 11]])]
    hidden = [model.model.embed_tokens(s) for s in seqs]
    last = evaluate_layers(config, hidden, lambda i, _: model.model.layers[i].state_dict())
    actual = model.lm_head(model.model.norm(last))
    ref = torch.cat([model(s, use_cache=False).logits[:, -1] for s in seqs])
    torch.testing.assert_close(actual, ref, rtol=1.e-5, atol=1.e-6)


@torch.inference_mode()
def main(out):
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    from weights import resolve

    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    torch.set_float32_matmul_precision('highest')
    check_forward()
    manifest = read(ROOT/'scripts/gptq8-files.json')
    folder = Path(resolve(manifest['repo'], manifest['revision']))
    config = AutoConfig.from_pretrained(folder)
    quant = read(folder/'config.json')['quantization_config']
    assert (quant['bits'], quant['group_size'], quant['sym'], quant['desc_act'], quant['checkpoint_format']) == (8, 128, True, False, 'gptq')
    config._attn_implementation = 'eager'
    assert all(kind=='full_attention' for kind in config.layer_types)
    files = read(folder/'model.safetensors.index.json')['weight_map']
    cases = prefixes()
    with ExitStack() as stack:
        shards = {name: stack.enter_context(safe_open(folder/name, framework='pt', device='cpu')) for name in set(files.values())}
        def tensor(key):
            return shards[files[key]].get_tensor(key)
        def load_layer(index, layer):
            weights = {}
            for name in layer.state_dict():
                key = f'model.layers.{index}.{name}'
                if key in files:
                    weights[name] = tensor(key).float()
                else:
                    prefix = key.removesuffix('weight')
                    weights[name] = dequantize(*(tensor(prefix+s) for s in ('qweight','qzeros','scales','g_idx')))
            return weights
        emb = tensor('model.embed_tokens.weight')
        hidden = [emb[torch.tensor(c['ids'])][None].float() for c in cases]
        last = evaluate_layers(config, hidden, load_layer)
        norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        norm.load_state_dict({'weight':tensor('model.norm.weight').float()})
        last = norm(last)
        head = tensor('lm_head.weight')
        logits = torch.cat([F.linear(last, chunk.float()) for chunk in head.split(4096)], dim=-1)
        for row, case in zip(logits, cases):
            ids = case.pop('ids')
            case.update(prefix_length=len(ids), prefix_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                        top_ids=row.topk(5).indices.tolist(), top_logits=row.topk(5).values.tolist(),
                        alternative_logits=row[case['alternatives']].tolist())
    report=dict(repo=manifest['repo'], revision=manifest['revision'], method='FP32 dequantization and eager CPU forward', cases=cases)
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args().out)
