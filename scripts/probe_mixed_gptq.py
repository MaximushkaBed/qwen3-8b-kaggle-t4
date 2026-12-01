"""Measure drift when switching selected Qwen projections from the released GPTQ8 to GPTQ4 weights."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path

import torch

from probe_gptq8_margins import check_forward, dequantize
from probe_precision import PASSAGES
from weights import resolve

MODELS = {8: ('JunHowie/Qwen3-8B-GPTQ-Int8', 'e131f54dea2ba1f99bbee218f75548ed00646cb9'),
          4: ('JunHowie/Qwen3-8B-GPTQ-Int4', 'f08c8ea5f60e1fe34ff4a45edb58e8ca958560c3')}
VARIANTS = ('w8', 'w4_gate_up', 'w4_mlp', 'w4')


def bits_for(variant, name):
    if variant == 'w4' or (variant == 'w4_mlp' and name.startswith('mlp.')):
        return 4
    if variant == 'w4_gate_up' and name in ('mlp.gate_proj.weight', 'mlp.up_proj.weight'):
        return 4
    return 8


@torch.inference_mode()
def run(out):
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding

    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    torch.set_float32_matmul_precision('highest')
    check_forward()
    paths = {bits: Path(resolve(*model)) for bits, model in MODELS.items()}
    cfg = AutoConfig.from_pretrained(paths[8])
    cfg._attn_implementation = 'eager'
    for bits, path in paths.items():
        code = json.loads((path/'config.json').read_text())
        q = code['quantization_config']
        assert (q['bits'], q['group_size'], q['sym'], q['desc_act'], q['checkpoint_format']) == (bits,128,True,False,'gptq')
        for key in ('hidden_size','intermediate_size','num_hidden_layers','num_attention_heads','num_key_value_heads','vocab_size'):
            assert code[key] == getattr(cfg,key)
    tokenizer = AutoTokenizer.from_pretrained(paths[8], padding_side='right')
    batch = tokenizer(PASSAGES, padding=True, return_tensors='pt')
    assert torch.equal(batch.input_ids, AutoTokenizer.from_pretrained(paths[4], padding_side='right')(
        PASSAGES, padding=True, return_tensors='pt').input_ids)
    with ExitStack() as stack:
        readers = {}
        for bits, path in paths.items():
            files = json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
            shards = {s:stack.enter_context(safe_open(path/s, framework='pt', device='cpu')) for s in set(files.values())}
            readers[bits] = {k:shards[s] for k,s in files.items()}
        def tensor(bits, key):
            return readers[bits][key].get_tensor(key)
        # All variants have the same nonquantized parameters, including norms and the head.
        def shared(key):
            t = tensor(8, key)
            if not torch.equal(t, tensor(4, key)):
                raise ValueError(f'Checkpoint nonquantized parameters differ: {key}')
            return t
        embedding = shared('model.embed_tokens.weight')[batch.input_ids].float()
        hidden = dict.fromkeys(VARIANTS, embedding)
        length = batch.input_ids.shape[1]
        positions = torch.arange(length)[None]
        mask = torch.full((1,1,length,length), float('-inf')).triu(1)
        rotary = Qwen3RotaryEmbedding(cfg)(hidden['w8'], positions)
        for i in range(cfg.num_hidden_layers):
            with torch.device('meta'):
                layer = Qwen3DecoderLayer(cfg, i).eval()
            weights = {4:{}, 8:{}}
            for name in layer.state_dict():
                key = f'model.layers.{i}.{name}'
                if key in readers[8]:
                    weights[8][name] = weights[4][name] = shared(key).float()
                else:
                    prefix = key.removesuffix('weight')
                    for bits in (8,4):
                        weights[bits][name] = dequantize(*(tensor(bits,prefix+k) for k in
                                ('qweight','qzeros','scales','g_idx')), bits=bits)
            for v in VARIANTS:
                layer.load_state_dict({k:weights[bits_for(v,k)][k] for k in weights[8]}, assign=True)
                y = layer(hidden[v], attention_mask=mask, position_ids=positions, position_embeddings=rotary)
                hidden[v] = y[0] if isinstance(y,tuple) else y
            del weights,layer
        norm = Qwen3RMSNorm(cfg.hidden_size,eps=cfg.rms_norm_eps)
        norm.load_state_dict({'weight':shared('model.norm.weight').float()})
        head = shared('lm_head.weight')
        valid = batch.attention_mask[:,8:].bool()
        labels = batch.input_ids[:,8:][valid]
        logits = {v:norm(h[:,7:-1][valid]) for v,h in hidden.items()}
        report = dict(models=MODELS, passages=len(PASSAGES), positions=len(labels), results={})
        # Bound peak memory for a 152k-token vocabulary.
        totals = {v:[0,0.,0.] for v in VARIANTS}
        for start in range(0,len(labels),32):
            sl = slice(start,start+32)
            scores = {v:torch.cat([h[sl] @ part.float().T for part in head.split(4096)],dim=-1).log_softmax(-1)
                      for v,h in logits.items()}
            ref = scores['w8']
            for v,s in scores.items():
                totals[v][0] += (ref.argmax(-1)==s.argmax(-1)).sum().item()
                totals[v][1] += (ref.exp()*(ref-s)).sum().item()
                totals[v][2] -= s.gather(1,labels[sl,None]).sum().item()
        for v,(agree,kl,nll) in totals.items():
            report['results'][v] = dict(top1_matches=agree,mean_kl_vs_w8=kl/len(labels),next_token_nll=nll/len(labels))
        out.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args().out)
