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

from mixed_gptq import MODELS, RESTORED_LAYERS, VARIANTS, bits_for

# Written separately from the calibration passages. These are never used to rank layers.
HOLDOUT = [
    'Mira sets the metronome to sixty beats per minute. After the second bell she turns the dial halfway back and writes the new interval in her notebook.',
    'The brass key fits the greenhouse, but the iron one opens the shed. Anton wraps the keys in separate cloths before crossing the flooded garden.',
    'In the archive, every fourth shelf holds maps. The curator moves shelf labels instead of the maps and records each change on a slip of paper.',
    'A callback can observe a stale value when its closure was created before the update. The test calls the callback twice and records the returned pair.',
    'For the night shift, assign one mechanic to the pump and two to the valves. Switch them after midnight so everyone learns both inspections.',
    'Le carnet reste ouvert sur la table. Avant de fermer la fenêtre, Nina marque la dernière page avec un morceau de ficelle bleue.',
    'Проводник вышел на платформу раньше пассажиров. Только когда погас зелёный фонарь, он заметил у скамейки чей-то раскрытый зонт.',
    'El barco llegó con la marea baja. Mientras los pasajeros esperaban, la tripulación midió el fondo con una cuerda marcada.',
    'Consider a list containing red, blue, red and green. Traversing from right to left and retaining each first occurrence changes the order of the distinct colors.',
    'On a cold morning the small battery charged slowly. By noon the sensor reported a warmer case, although the voltage at the terminals had barely changed.',
    'A clerk copies the last digit from each receipt. She circles a pair whenever consecutive receipts end in the same digit, even if the shop names differ.',
    'The violinist pauses before the final phrase. From behind the curtain a stagehand can hear the bow change direction, but cannot see which string is vibrating.',
    'When two buses arrive together, the first one fills quickly. The dispatcher asks the second driver to leave first at the next stop and measures the gap again.',
    'The function takes a tuple of coordinates and returns the index of the smallest absolute value. If magnitudes tie, the earliest coordinate wins.',
    'Dans le potager, les plants près du mur mûrissent plus tôt. La jardinière note aussi les heures d’ombre pour comparer deux étés successifs.',
    'Если отлить половину воды из высокого стакана в широкую чашку, объём сохранится. Школьник проверяет это, переливая воду обратно через воронку.',
]


@torch.inference_mode()
def run(out, variants=VARIANTS, *, passages=PASSAGES, rank_down=False, down_layers=None,
        rank_gate=False, gate_layers=None):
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
    batch = tokenizer(passages, padding=True, return_tensors='pt')
    assert torch.equal(batch.input_ids, AutoTokenizer.from_pretrained(paths[4], padding_side='right')(
        passages, padding=True, return_tensors='pt').input_ids)
    down_layers = down_layers or {}
    gate_layers = gate_layers or {}
    sensitivity = []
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
        hidden = dict.fromkeys(variants, embedding)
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
            for v in variants:
                base = 'w8_first12' if v in down_layers else v
                if v in gate_layers:
                    base = 'w4_gate_up' if i in gate_layers[v] else 'w8'
                chosen = {k:weights[bits_for(base,k,i)][k] for k in weights[8]}
                down = 'mlp.down_proj.weight'
                if i in down_layers.get(v, ()):
                    chosen[down] = weights[4][down]
                layer.load_state_dict(chosen, assign=True)
                if rank_down and v == 'w8_first12':
                    inputs = []
                    handle = layer.mlp.down_proj.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
                before = hidden[v]
                y = layer(before, attention_mask=mask, position_ids=positions, position_embeddings=rotary)
                hidden[v] = y[0] if isinstance(y,tuple) else y
                if rank_gate and v == 'w8':
                    # Swap the two projections together, just as a fused Marlin layer would.
                    alternate = dict(chosen)
                    for key in ('mlp.gate_proj.weight', 'mlp.up_proj.weight'):
                        alternate[key] = weights[4][key]
                    layer.load_state_dict(alternate, assign=True)
                    changed = layer(before, attention_mask=mask, position_ids=positions, position_embeddings=rotary)
                    changed = changed[0] if isinstance(changed, tuple) else changed
                    delta = (changed - hidden[v]).square().sum(-1)
                    reference = hidden[v].square().sum(-1).clamp_min(1e-12)
                    sensitivity.append(float((delta / reference)[batch.attention_mask.bool()].mean()))
                if rank_down and v == 'w8_first12':
                    handle.remove()
                    activations, = inputs
                    error = torch.nn.functional.linear(activations, weights[4][down] - weights[8][down])
                    relative = error.square().sum(-1) / hidden[v].square().sum(-1).clamp_min(1e-12)
                    sensitivity.append(float(relative[batch.attention_mask.bool()].mean()))
            del weights,layer
        norm = Qwen3RMSNorm(cfg.hidden_size,eps=cfg.rms_norm_eps)
        norm.load_state_dict({'weight':shared('model.norm.weight').float()})
        head = shared('lm_head.weight')
        valid = batch.attention_mask[:,8:].bool()
        labels = batch.input_ids[:,8:][valid]
        logits = {v:norm(h[:,7:-1][valid]) for v,h in hidden.items()}
        report = dict(models=MODELS, passages=len(passages), positions=len(labels), results={})
        if rank_down:
            report['relative_down_error'] = sensitivity
        if rank_gate:
            report['relative_gate_error'] = sensitivity
        if gate_layers:
            report['gate_layers'] = gate_layers
        if down_layers:
            report['down_layers'] = down_layers
        # Bound peak memory for a 152k-token vocabulary.
        totals = {v:[0,0.,0.] for v in variants}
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
        return report


def study_down(out):
    calibration = run(out.with_name(out.stem + '-calibration.json'), ('w8', 'w8_first12'), rank_down=True)
    errors = calibration['relative_down_error']
    assert len(errors) == 36 and all(0 <= e < float('inf') for e in errors)
    order = sorted(range(len(errors)), key=errors.__getitem__)
    candidates = {f'down{n}': sorted(order[:n]) for n in (8, 16, 24)}
    report = run(out, ('w8', 'w8_first12', *candidates), passages=HOLDOUT, down_layers=candidates)
    ref = report['results']['w8_first12']
    eligible = []
    for name in candidates:
        row = report['results'][name]
        if (row['top1_matches'] >= ref['top1_matches'] - 0.01 * report['positions']
                and row['mean_kl_vs_w8'] <= 1.1 * ref['mean_kl_vs_w8']
                and row['next_token_nll'] <= ref['next_token_nll'] + 0.02):
            eligible.append(name)
    report['selection'] = max(eligible, key=lambda name: len(candidates[name]), default=None)
    report['rule'] = 'Most down projections at GPTQ4 with top-1 loss <= 1 pp, KL <= 1.10x, and NLL increase <= 0.02 versus first12'
    out.write_text(json.dumps(report, indent=2) + '\n')
    print('Selected:', report['selection'], flush=True)


def study_gate(out):
    calibration = run(out.with_name(out.stem + '-calibration.json'), ('w8',), rank_gate=True)
    errors = calibration['relative_gate_error']
    if len(errors) != 36 or not all(0 <= e < float('inf') for e in errors):
        raise ValueError('Expected one finite error per Qwen3 layer')
    order = sorted(range(len(errors)), key=errors.__getitem__)
    candidates = {f'gate{n}': sorted(order[:n]) for n in (6, 12, 18)}
    report = run(out, ('w8', 'w8_first12', *candidates), passages=HOLDOUT, gate_layers=candidates)
    report['calibration_relative_gate_error'] = errors
    reference = report['results']['w8']
    report['quality_screen'] = {
        name: row['top1_matches'] >= 0.97 * report['positions']
        and row['next_token_nll'] <= reference['next_token_nll'] + 0.01
        for name, row in report['results'].items() if name in candidates
    }
    out.write_text(json.dumps(report, indent=2) + '\n')
    print('Held-out quality screen:', report['quality_screen'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--restore-layers', action='store_true',
                        help='Compare three fixed 12-layer GPTQ8 blocks with GPTQ8 and full gate/up GPTQ4')
    modes.add_argument('--study-down', action='store_true', help='Rank down projections, then compare fixed layer sets on separate passages')
    modes.add_argument('--study-gate', action='store_true',
                       help='Rank gate/up pairs on calibration passages and measure held-out drift from GPTQ8')
    args = parser.parse_args()
    if args.study_gate:
        study_gate(args.out)
    elif args.study_down:
        study_down(args.out)
    else:
        run(args.out, ('w8', 'w4_gate_up', *RESTORED_LAYERS) if args.restore_layers else VARIANTS)
