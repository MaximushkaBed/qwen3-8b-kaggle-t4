"""Replay greedy disagreements on CPU with the pinned symmetric GPTQ target."""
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


def dequantize(qweight, qzeros, scales, groups, bits=8):
    # Legacy symmetric GPTQ stores (zero point - 1) on the packed output axis.
    if bits not in (4, 8):
        raise ValueError('Expected a 4- or 8-bit symmetric checkpoint')
    packed = 32 // bits
    zero = 1 << (bits - 1)
    packed_zero = sum((zero - 1) << i for i in range(0, 32, bits))
    inputs, outputs = qweight.shape[0] * packed, qweight.shape[1]
    if (scales.shape != (inputs // 128, outputs) or qzeros.shape != (inputs // 128, outputs // packed)
            or not torch.equal(groups, torch.arange(inputs, dtype=groups.dtype) // 128)
            or not (qzeros == packed_zero).all()):
        raise ValueError('Unsupported GPTQ grouping or zero points')
    shifts = torch.arange(0, 32, bits, dtype=torch.int32)
    codes = ((qweight[:, None, :] >> shifts[None, :, None]) & (2 * zero - 1)).reshape(inputs, outputs)
    weights = (codes.float().reshape(-1, 128, outputs) - zero) * scales.float()[:, None, :]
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


class TwoRankRowLinear(torch.nn.Module):
    """Approximate a TP2 row-parallel projection with two rounded local outputs."""

    def __init__(self, linear):
        super().__init__()
        if linear.bias is not None or linear.in_features % 2:
            raise ValueError('Expected an even, bias-free input projection')
        self.weight = linear.weight

    def forward(self, x):
        x0, x1 = x.chunk(2, dim=-1)
        w0, w1 = self.weight.chunk(2, dim=1)
        return F.linear(x0, w0) + F.linear(x1, w1)


def evaluate_layers(config, hidden, load_layer, two_rank=False):
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding

    rotary = Qwen3RotaryEmbedding(config)
    positions = [torch.arange(h.shape[1])[None, :] for h in hidden]
    masks = [torch.full((1, 1, h.shape[1], h.shape[1]), float('-inf'), dtype=h.dtype).triu(1) for h in hidden]
    cos_sin = [rotary(h, pos) for h, pos in zip(hidden, positions)]
    for index in range(config.num_hidden_layers):
        with torch.device('meta'):
            layer = Qwen3DecoderLayer(config, index).eval()
        layer.load_state_dict(load_layer(index, layer), assign=True, strict=True)
        if two_rank:
            layer.self_attn.o_proj = TwoRankRowLinear(layer.self_attn.o_proj)
            layer.mlp.down_proj = TwoRankRowLinear(layer.mlp.down_proj)
        for i, x in enumerate(hidden):
            y = layer(x, attention_mask=masks[i], position_ids=positions[i], position_embeddings=cos_sin[i])
            hidden[i] = y[0] if isinstance(y, tuple) else y
        del layer
    return torch.cat([h[:, -1] for h in hidden])


@torch.inference_mode()
def check_forward(dtype=torch.float32):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(470)
    config = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=96,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    config._attn_implementation = 'eager'
    model = Qwen3ForCausalLM(config).eval().to(dtype)
    # Keep rotary frequencies in FP32 in both forwards while rounding learned weights.
    model.model.rotary_emb = type(model.model.rotary_emb)(config)
    seqs = [torch.tensor([[3, 12, 5, 27]]), torch.tensor([[7, 9, 17, 2, 1, 4, 11]])]
    hidden = [model.model.embed_tokens(s) for s in seqs]
    last = evaluate_layers(config, hidden, lambda i, _: model.model.layers[i].state_dict())
    actual = model.lm_head(model.model.norm(last))
    ref = torch.cat([model(s, use_cache=False, logits_to_keep=1).logits[:, -1] for s in seqs])
    tolerance = 1.e-6 if dtype == torch.float32 else 2.e-4
    torch.testing.assert_close(actual, ref, rtol=1.e-5, atol=tolerance)
    linear = model.model.layers[0].self_attn.o_proj
    data = torch.randn(3, linear.in_features, dtype=dtype)
    partials = [F.linear(x.double(), w.double()).to(dtype)
                for x, w in zip(data.chunk(2, dim=-1), linear.weight.chunk(2, dim=1))]
    torch.testing.assert_close(TwoRankRowLinear(linear)(data), sum(partials),
                               rtol=1.e-5, atol=tolerance)


@torch.inference_mode()
def main(out, arithmetic, target='gptq8', cases_path=None):
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    from weights import resolve
    from mixed_gptq import bits_for

    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    torch.set_float32_matmul_precision('highest')
    dtype = torch.float32 if arithmetic == 'fp32' else torch.float16
    check_forward(dtype)
    if target == 'restored' and cases_path is None:
        raise ValueError('Provide captured prefixes for the restored target')
    filename = 'restored-gate-files.json' if target == 'restored' else 'gptq8-files.json'
    variant = 'w8_first12' if target == 'restored' else 'w8'
    manifest = read(ROOT/'scripts'/filename)
    folder = Path(resolve(manifest['repo'], manifest['revision']))
    config = AutoConfig.from_pretrained(folder)
    quant = read(folder/'config.json')['quantization_config']
    assert (quant['bits'], quant['group_size'], quant['sym'], quant['desc_act'], quant['checkpoint_format']) == (8, 128, True, False, 'gptq')
    config._attn_implementation = 'eager'
    assert all(kind=='full_attention' for kind in config.layer_types)
    files = read(folder/'model.safetensors.index.json')['weight_map']
    cases = read(cases_path) if cases_path is not None else prefixes()
    with ExitStack() as stack:
        shards = {name: stack.enter_context(safe_open(folder/name, framework='pt', device='cpu')) for name in set(files.values())}
        def tensor(key):
            return shards[files[key]].get_tensor(key)
        def load_layer(index, layer):
            weights = {}
            for name in layer.state_dict():
                key = f'model.layers.{index}.{name}'
                if key in files:
                    weights[name] = tensor(key).to(dtype)
                else:
                    prefix = key.removesuffix('weight')
                    bits = bits_for(variant, name, index)
                    weights[name] = dequantize(*(tensor(prefix+s) for s in ('qweight','qzeros','scales','g_idx')), bits=bits).to(dtype)
            return weights
        emb = tensor('model.embed_tokens.weight')
        hidden = [emb[torch.tensor(c['ids'])][None].to(dtype) for c in cases]
        last = evaluate_layers(config, hidden, load_layer, two_rank=arithmetic == 'fp16-tp2')
        norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(dtype)
        norm.load_state_dict({'weight':tensor('model.norm.weight').to(dtype)})
        last = norm(last)
        head = tensor('lm_head.weight')
        logits = torch.cat([F.linear(last, chunk.to(dtype)) for chunk in head.split(4096)], dim=-1)
        if dtype == torch.float16:
            # Re-score the very same rounded final states at higher readout precision.
            wide = torch.cat([F.linear(last.float(), chunk.float()) for chunk in head.split(4096)], dim=-1)
            for row, case in zip(wide, cases):
                case['fp32_readout'] = dict(top_ids=row.topk(5).indices.tolist(),
                                            top_logits=row.topk(5).values.tolist(),
                                            alternative_logits=row[case['alternatives']].tolist())
        for row, case in zip(logits.float(), cases):
            ids = case.pop('ids')
            case.update(prefix_length=len(ids), prefix_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                        top_ids=row.topk(5).indices.tolist(), top_logits=row.topk(5).values.tolist(),
                        alternative_logits=row[case['alternatives']].tolist())
    report=dict(repo=manifest['repo'], revision=manifest['revision'], method='FP32 dequantization and eager CPU forward', arithmetic=arithmetic, cases=cases)
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--target', choices=('gptq8', 'restored'), default='gptq8')
    parser.add_argument('--cases', type=Path, help='JSON list of exact token prefixes and their two alternatives')
    parser.add_argument('--arithmetic', choices=('fp32', 'fp16', 'fp16-tp2'), default='fp32',
                        help='CPU arithmetic; tp2 adds two FP16 row-parallel partial outputs')
    args = parser.parse_args()
    main(args.out, args.arithmetic, args.target, args.cases)
