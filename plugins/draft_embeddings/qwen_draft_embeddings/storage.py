import torch
import torch.nn.functional as F


def pack_table(weight, bits):
    """Build a row-addressable table with one FP16 scale per vocabulary item."""
    if weight.dtype != torch.float16 or weight.ndim != 2 or bits not in (4, 8):
        raise ValueError("Expected an FP16 embedding matrix and 4 or 8 bits")
    rows, width = weight.shape
    if bits == 4 and width % 2:
        raise ValueError("Two four-bit codes share each byte")
    dtype = torch.uint8 if bits == 4 else torch.int8
    codes = torch.empty((rows, width * bits // 8), device=weight.device, dtype=dtype)
    scales = weight.new_empty((rows, 1))
    maximum = 2 ** (bits - 1) - 1
    for start in range(0, rows, 256):
        block = slice(start, start + 256)
        values = weight[block].float()
        scale = (values.abs().amax(-1, keepdim=True) / maximum).half()
        scales[block] = scale
        divisor = torch.where(scale > 0, scale, 1).float()
        rounded = (values / divisor).round().clamp(-maximum, maximum).to(torch.int8)
        if bits == 4:
            biased = (rounded + 8).to(torch.uint8)
            codes[block] = biased[:, ::2] | (biased[:, 1::2] << 4)
        else:
            codes[block] = rounded
    return codes, scales


def lookup(ids, codes, scales):
    selected = F.embedding(ids, codes)
    if codes.dtype == torch.uint8:
        lower = selected & 15
        upper = selected >> 4
        selected = torch.stack((lower, upper), dim=-1).flatten(-2).to(torch.int8) - 8
    return selected.to(scales.dtype) * F.embedding(ids, scales)
