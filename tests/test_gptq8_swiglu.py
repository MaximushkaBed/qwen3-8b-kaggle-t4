from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'plugins/t4_tensor_attention/tests'))
from bench_gptq8_swiglu import fragment_bytes
from kernel_model import GID, TIG, mma1688


def activate(gate, up):
    gate = gate.astype(np.float16).astype(np.float32)
    with np.errstate(over='ignore'):
        silu = gate / (1 + np.exp(-gate))
    return silu.astype(np.float16) * up.astype(np.float16)


@pytest.mark.parametrize('tokens', [1, 3, 4, 8])
@pytest.mark.parametrize('split', [1, 2, 4, 8])
def test_transposed_tensor_core_fragments_and_group_reduction(tokens, split):
    rng = np.random.default_rng(78)
    k, width = 1024, 32
    codes = rng.integers(0, 256, (2 * width, k), dtype=np.uint8)
    scales = (2.0 ** rng.integers(-10, -5, (k // 128, 2 * width))).astype(np.float16)
    weights = (codes.astype(np.float32) - 128) * np.repeat(scales.T, 128, axis=1)
    x = rng.integers(-5, 6, (tokens, k)).astype(np.float16)
    expected = activate(*np.split(x.astype(np.float32) @ weights.T, 2, axis=1))

    packed = fragment_bytes(codes)
    padded = np.zeros((8, k), np.float16)
    padded[:tokens] = x
    result = np.full_like(expected, np.nan)
    for block in range(width // 16):
        partial = np.zeros((2, split, 32, 4), dtype=np.float32)
        for side in (0, 1):
            tile = block + side * (width // 16)
            for chunk in range(k // 32):
                group = chunk // 4
                scales_for_lane = scales[group, 16 * tile + GID[:, None] + [0, 8]]
                acc = partial[side, group % split]
                for step in range(4):
                    word = packed[tile, chunk, :, 4*step:4*step+4].reshape(32, 2, 2)
                    a = ((word.astype(np.float32) - 128) * scales_for_lane[:, :, None]).astype(np.float16)
                    b = padded[GID[:, None], chunk*32 + step*8 + 2*TIG[:, None] + [0, 1]]
                    acc[:] = mma1688(acc, a, b)
        values = activate(*partial.sum(axis=1))
        for slot in range(4):
            token = 2*TIG + slot % 2
            keep = token < tokens
            result[token[keep], block*16 + GID[keep] + 8*(slot//2)] = values[keep, slot]
    np.testing.assert_array_equal(result, expected)


def test_repack_serving_marlin_storage_matches_reference_layout():
    torch = pytest.importorskip("torch")
    sys.path.insert(0, str(ROOT / "plugins/t4_tensor_attention"))
    from qwen_t4_tensor_attention.swiglu import pack_weights

    k, n = 384, 192
    rng = np.random.default_rng(1927)
    codes = rng.integers(0, 256, (n, k), dtype=np.uint8)
    scales = rng.standard_normal((k//128, n)).astype(np.float16)
    # Encode each 16x64 tile by the byte indices read by Marlin.
    storage = np.empty((k//16, n//64, 32, 4, 2, 4), dtype=np.uint8)
    for kt, nt, lane, tile, half, byte in np.ndindex(storage.shape):
        row = kt*16 + (lane%4)*2 + (0, 8, 1, 9)[byte]
        column = nt*64 + tile*16 + half*8 + lane//4
        storage[kt, nt, lane, tile, half, byte] = codes[column, row]
    packed = torch.from_numpy(storage.reshape(k//16, n*16).view(np.int32))
    marlin_scales = scales.reshape(k//128, -1, 8, 8).swapaxes(-1, -2).copy()
    native, restored = pack_weights(packed, torch.from_numpy(marlin_scales.reshape(scales.shape)))
    expected = fragment_bytes(codes)
    np.testing.assert_array_equal(native.numpy().reshape(expected.shape), expected)
    np.testing.assert_array_equal(restored.numpy().reshape(scales.shape), scales)
