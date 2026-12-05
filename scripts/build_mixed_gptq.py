"""Assemble one fixed Qwen3 target from the pinned GPTQ4 and GPTQ8 releases."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from mixed_gptq import MODELS, RESTORED_LAYERS, bits_for
from weights import resolve

INDEX = 'model.safetensors.index.json'
SUFFIXES = {'qweight', 'qzeros', 'scales', 'g_idx'}


def selection(variant, key):
    parts = key.split('.')
    if len(parts) == 6 and parts[:2] == ['model','layers'] and parts[-1] in SUFFIXES:
        return bits_for(variant, '.'.join(parts[3:5]) + '.weight', int(parts[2]))
    return 8


def override(variant):
    projections = ['gate_proj', 'up_proj', 'gate_up_proj']
    layers = r'\d+'
    if variant == 'w4_mlp':
        projections.append('down_proj')
    elif variant in RESTORED_LAYERS:
        quantized = [str(i) for i in range(36) if bits_for(variant, 'mlp.gate_proj.weight', i) == 4]
        layers = '(?:' + '|'.join(quantized) + ')'
    elif variant != 'w4_gate_up':
        raise ValueError(f'Unsupported mixed checkpoint variant: {variant}')
    return {rf'+:^model\.layers\.{layers}\.mlp\.(?:' + '|'.join(projections) + ')$': {'bits':4}}


def build(paths, dest, variant, *, expected_files=None):
    from safetensors import safe_open
    from safetensors.torch import save_file
    indices = {b:json.loads((p/INDEX).read_text())['weight_map'] for b,p in paths.items()}
    if indices[4].keys() != indices[8].keys():
        raise ValueError('The two checkpoints have different parameter names')
    grouped = defaultdict(list)
    for name in indices[8]:
        b = selection(variant,name)
        grouped[b, indices[b][name]].append(name)
    chosen = sum(selection(variant,n)==4 and n.endswith('.qweight') for n in indices[8])
    cfg = json.loads((paths[8]/'config.json').read_text())
    layers = cfg['num_hidden_layers']
    if variant in RESTORED_LAYERS and layers != 36:
        raise ValueError('Layer restoration requires the 36-layer Qwen3-8B checkpoint')
    expected = sum(bits_for(variant, name, i) == 4 for i in range(layers)
                   for name in ('mlp.gate_proj.weight', 'mlp.up_proj.weight', 'mlp.down_proj.weight'))
    if chosen != expected:
        raise ValueError('Wrong count of selected MLP matrices')
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp)/'model'
        stage.mkdir()
        mapping = {}
        total = 0
        # Shard numbering is independent of cache and mount directory names.
        ordered = sorted(grouped, key=lambda item: (-item[0], item[1]))
        for i, (bits, filename) in enumerate(ordered, 1):
            source = paths[bits]/filename
            names = grouped[bits, filename]
            shard = f'model-{i:05d}-of-{len(grouped):05d}.safetensors'
            with safe_open(source,framework='pt',device='cpu') as reader:
                tensors = {n:reader.get_tensor(n) for n in names}
                save_file(tensors,stage/shard,metadata={'format':'pt'})
                total += sum(t.nbytes for t in tensors.values())
                mapping.update(dict.fromkeys(names,shard))
                del tensors
        for name in ('added_tokens.json','chat_template.jinja','generation_config.json','merges.txt',
                     'special_tokens_map.json','tokenizer.json','tokenizer_config.json','vocab.json'):
            shutil.copyfile(paths[8]/name,stage/name)
        shutil.copyfile(Path(__file__).resolve().parents[1]/'third_party/qwen/LICENSE',stage/'LICENSE')
        quant = cfg['quantization_config']
        quant['dynamic'] = override(variant)
        for name,value in [('config.json',cfg),('quantize_config.json',quant),
                           (INDEX,dict(metadata={'total_size':total},weight_map=mapping))]:
            (stage/name).write_text(json.dumps(value,indent=2)+'\n')
        report = dict(variant=variant, models=MODELS, tensors=len(mapping), tensor_bytes=total,
                      four_bit_matrices=chosen, override=quant['dynamic'])
        (stage/'README.md').write_text(
            f"# Qwen3-8B mixed GPTQ target ({variant})\n\n"
            "The target uses fixed 4-bit MLP projections and 8-bit projections elsewhere. "
            "The sources file records the projection rule, checkpoint revisions and packed size. "
            "Both source releases derive from Qwen/Qwen3-8B and carry the Apache-2.0 license.\n\n"
            + ''.join(f"- https://huggingface.co/{repo}/tree/{revision}\n" for repo,revision in MODELS.values()))
        (stage/'sources.json').write_text(json.dumps(report,indent=2)+'\n')
        files = {}
        for path in sorted(stage.iterdir()):
            with path.open('rb') as stream:
                files[path.name] = dict(bytes=path.stat().st_size, sha256=hashlib.file_digest(stream,'sha256').hexdigest())
        manifest_bytes = (json.dumps(files,indent=2)+'\n').encode()
        (stage/'manifest.json').write_bytes(manifest_bytes)
        if expected_files is not None:
            # The restored target also pins the manifest itself, which cannot list its own digest.
            if 'manifest.json' in expected_files:
                files['manifest.json'] = dict(bytes=len(manifest_bytes), sha256=hashlib.sha256(manifest_bytes).hexdigest())
            if files != expected_files:
                raise ValueError('Rebuilt checkpoint does not match the pinned mixed GPTQ weights')
        stage.rename(dest)
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',choices=('w4_gate_up','w4_mlp', *RESTORED_LAYERS),required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    paths = {bits:Path(resolve(*m)) for bits,m in MODELS.items()}
    print(json.dumps(build(paths,args.out,args.variant)),flush=True)
