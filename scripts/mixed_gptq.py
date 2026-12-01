"""Public GPTQ revisions and static selection of projection precision."""
MODELS = {8: ('JunHowie/Qwen3-8B-GPTQ-Int8', 'e131f54dea2ba1f99bbee218f75548ed00646cb9'),
          4: ('JunHowie/Qwen3-8B-GPTQ-Int4', 'f08c8ea5f60e1fe34ff4a45edb58e8ca958560c3')}
VARIANTS = ('w8', 'w4_gate_up', 'w4_mlp', 'w4')


def bits_for(variant, name):
    if variant == 'w4' or (variant == 'w4_mlp' and name.startswith('mlp.')):
        return 4
    if variant == 'w4_gate_up' and name in ('mlp.gate_proj.weight', 'mlp.up_proj.weight'):
        return 4
    return 8
