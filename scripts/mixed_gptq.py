"""Public GPTQ revisions and static selection of projection precision."""
MODELS = {8: ('JunHowie/Qwen3-8B-GPTQ-Int8', 'e131f54dea2ba1f99bbee218f75548ed00646cb9'),
          4: ('JunHowie/Qwen3-8B-GPTQ-Int4', 'f08c8ea5f60e1fe34ff4a45edb58e8ca958560c3')}
VARIANTS = ('w8', 'w4_gate_up', 'w4_mlp', 'w4')
RESTORED_LAYERS = {
    'w4_low_drift_12': frozenset(range(36)).difference((0, 1, 2, 3, 24, 25, 26, 27, 29, 30, 31, 34)),
    'w8_first12': range(0, 12),
    'w8_middle12': range(12, 24),
    'w8_last12': range(24, 36),
}


def bits_for(variant, name, layer=None):
    if variant in RESTORED_LAYERS:
        if layer is None or not 0 <= layer < 36:
            raise ValueError('The layer study requires a Qwen3-8B layer index in [0, 35]')
        variant = 'w8' if layer in RESTORED_LAYERS[variant] else 'w4_gate_up'
    if variant == 'w4' or (variant == 'w4_mlp' and name.startswith('mlp.')):
        return 4
    if variant == 'w4_gate_up' and name in ('mlp.gate_proj.weight', 'mlp.up_proj.weight'):
        return 4
    return 8
