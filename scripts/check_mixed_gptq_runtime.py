"""Load the mixed GPTQ target on both T4s, inspect its projections, and generate fixed-length replies."""
import argparse
import json
from pathlib import Path
import time

from mixed_gptq import bits_for


class MixedTargetInspection:
    def inspect_mixed_projections(self):
        from collections import Counter
        from vllm.distributed import get_tensor_model_parallel_rank

        counts = Counter()
        for name, module in self.get_model().named_modules():
            parts = name.split('.')
            if len(parts) < 2 or parts[-2] not in ('mlp', 'self_attn'):
                continue
            projection = parts[-1]
            if projection not in ('qkv_proj', 'o_proj', 'gate_up_proj', 'down_proj'):
                continue
            method = module.quant_method
            counts[(projection, method.quant_type.size_bits, type(method.kernel).__name__)] += 1
        return dict(rank=get_tensor_model_parallel_rank(),
                    projections=[dict(name=k[0],bits=k[1],kernel=k[2],layers=v) for k,v in sorted(counts.items())])


def check_ranks(reports, variant):
    expected_names = {'qkv_proj','o_proj','gate_up_proj','down_proj'}
    if sorted(r['rank'] for r in reports) != [0,1]:
        raise ValueError('Both TP2 ranks must report their loaded kernels')
    for r in reports:
        rows = r['projections']
        if len(rows) != 4 or {row['name'] for row in rows} != expected_names:
            raise ValueError(f'Expected four target projections: {rows}')
        for row in rows:
            projected = {'gate_up_proj':'mlp.gate_proj.weight','down_proj':'mlp.down_proj.weight'}.get(
                row['name'], 'self_attn.o_proj.weight')
            if (row['layers'],row['bits'],row['kernel']) != (36,bits_for(variant,projected),'MarlinLinearKernel'):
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
