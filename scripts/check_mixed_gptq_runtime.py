"""Load the mixed GPTQ target on both T4s, inspect its projections, and generate fixed-length replies."""
import argparse
import json
from pathlib import Path
import time

from mixed_gptq import bits_for


class MixedTargetInspection:
    def inspect_mixed_projections(self):
        from collections import defaultdict
        from vllm.distributed import get_tensor_model_parallel_rank

        groups = defaultdict(list)
        for name, module in self.get_model().named_modules():
            parts = name.split('.')
            if len(parts) < 2 or parts[-2] not in ('mlp', 'self_attn'):
                continue
            projection = parts[-1]
            if projection not in ('qkv_proj', 'o_proj', 'gate_up_proj', 'down_proj'):
                continue
            method = module.quant_method
            index = int(parts[parts.index('layers') + 1])
            groups[(projection, method.quant_type.size_bits, type(method.kernel).__name__)].append(index)
        return dict(rank=get_tensor_model_parallel_rank(),
                    projections=[dict(name=k[0],bits=k[1],kernel=k[2],layers=len(ids),layer_ids=sorted(ids))
                                 for k,ids in sorted(groups.items())])


def check_ranks(reports, variant):
    projections = {'qkv_proj':'self_attn.q_proj.weight', 'o_proj':'self_attn.o_proj.weight',
                   'gate_up_proj':'mlp.gate_proj.weight', 'down_proj':'mlp.down_proj.weight'}
    expected = {}
    for name, weight in projections.items():
        for i in range(36):
            expected.setdefault((name,bits_for(variant,weight,i)), []).append(i)
    if sorted(r['rank'] for r in reports) != [0,1]:
        raise ValueError('Both TP2 ranks must report their loaded kernels')
    for r in reports:
        rows = r['projections']
        if len(rows) != len(expected) or {(row['name'],row['bits']) for row in rows} != expected.keys():
            raise ValueError(f'Unexpected set of runtime projections: {rows}')
        for row in rows:
            ids = expected[row['name'],row['bits']]
            if (row['layers'],row['kernel']) != (len(ids),'MarlinLinearKernel'):
                raise ValueError(f'Unexpected runtime projection: {row}')
            # Older reports omit layer indices and only support uniform precision per projection.
            if row.get('layer_ids', list(range(36))) != ids:
                raise ValueError(f'Unexpected runtime projection: {row}')


if __name__=='__main__':
    from vllm import LLM, SamplingParams

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target',type=Path,required=True)
    parser.add_argument('--draft',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    variant = json.loads((args.target/'sources.json').read_text())['variant']
    start = time.monotonic()
    engine = LLM(model=str(args.target), dtype='half', tensor_parallel_size=2, enforce_eager=True,
                 max_model_len=512, max_num_seqs=8, gpu_memory_utilization=.90,
                 attention_config={'backend':'TRITON_ATTN'},
                 worker_extension_cls='check_mixed_gptq_runtime.MixedTargetInspection',
                 speculative_config=dict(method='eagle3',model=str(args.draft),num_speculative_tokens=3,
                                         rejection_sample_method='standard'))
    init = time.monotonic()-start
    ranks = engine.collective_rpc('inspect_mixed_projections')
    check_ranks(ranks,variant)
    prompts = ['A water meter records 14 liters on Monday and 17 on Tuesday. Their sum is',
               'The list contains a red cup and a blue cup. Write one short sentence about it.']
    responses = engine.generate(prompts,SamplingParams(temperature=0,ignore_eos=True,max_tokens=24),use_tqdm=False)
    ids = [list(r.outputs[0].token_ids) for r in responses]
    if len(ids)!=2 or any(len(seq)!=24 for seq in ids):
        raise ValueError('Expected two complete 24-token generations')
    result = dict(variant=variant,engine_init_seconds=init,ranks=ranks,prompts=prompts,output_ids=ids)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
