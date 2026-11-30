"""Reconstruct an FP16 draft row from a shared target row and two-bit corrections."""
import torch
import torch.nn.functional as F


def bf16_words(value):
    bits = value.float().contiguous().view(torch.int32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) & 0xffff


def from_words(words):
    return (words << 16).contiguous().view(torch.float32).to(torch.float16)


def pack_exact(source, draft):
    if source.dtype != torch.float16 or draft.dtype != torch.float16 or source.shape != draft.shape:
        raise ValueError("Expected aligned FP16 target and draft shards")
    rows, width = source.shape
    if width % 64 or not rows:
        raise ValueError("Expected nonempty rows divisible into blocks of 64")
    scales = draft.new_empty(rows, 1)
    codes = torch.empty((rows, width // 4), device=source.device, dtype=torch.uint8)
    overrides = torch.zeros((rows, width // 64), device=source.device, dtype=torch.int32)
    # Zero indexes a dummy block, allowing a static-shape gather during inference.
    verbatim = [draft.new_zeros(1, 64)]
    next_index = 1
    for start in range(0, rows, 256):
        group = slice(start, start + 256)
        a, b = source[group].float(), draft[group]
        energy = (a * a).sum(-1, keepdim=True)
        scale = torch.where(energy > 0, (a * b).sum(-1, keepdim=True) / energy, 1.).half()
        scales[group] = scale
        predicted = bf16_words(a * scale.float())
        true = bf16_words(b)
        delta = true - predicted
        exceptional = ((delta < -2) | (delta > 1)
                       | (from_words(true).view(torch.int16) != b.view(torch.int16)))
        wide = exceptional.reshape(-1, 64).any(-1)
        packed = (delta + 2).clamp(0, 3).to(torch.uint8).reshape(len(b), -1, 4)
        codes[group] = packed[..., 0] | (packed[..., 1] << 2) | (packed[..., 2] << 4) | (packed[..., 3] << 6)
        raw_blocks = b.reshape(-1, 64)[wide]
        end = next_index + len(raw_blocks)
        overrides[group].view(-1)[wide] = torch.arange(next_index, end, device=source.device, dtype=torch.int32)
        verbatim.append(raw_blocks)
        next_index = end
    return scales, codes, overrides, torch.cat(verbatim)


def lookup_exact(ids, source, scales, codes, overrides, verbatim):
    a = F.embedding(ids, source)
    predicted = bf16_words(a.float() * F.embedding(ids, scales).float())
    packed = F.embedding(ids, codes)
    small = torch.stack((packed & 3, (packed >> 2) & 3, (packed >> 4) & 3, packed >> 6), dim=-1)
    regular = from_words(predicted + small.flatten(-2).int() - 2).unflatten(-1, (-1, 64))
    indexes = F.embedding(ids, overrides)
    fallback = F.embedding(indexes.long(), verbatim)
    return torch.where((indexes != 0).unsqueeze(-1), fallback, regular).flatten(-2)
