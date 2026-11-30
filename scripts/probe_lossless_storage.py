"""CPU-only probe: can the pinned Qwen3-8B BF16 weights be stored exactly in a random-access 12-bit format?

Each BF16 tensor is a flat stream of 16-bit words cut into blocks of 128 words. Per block:
  desc   uint32  bit 31 = 0: bits 0-7 hold base exponent; nibble n < 15 -> exponent base + n, 15 -> 0
                 bit 31 = 1: bits 0-30 hold overflow index k; exponent = low nibble | high[k] nibble << 4
  sm     128 B   sign << 7 | 7-bit mantissa, one byte per word
  nib    64 B    exponent nibbles, word 2j in the low half and word 2j + 1 in the high half of byte j
  high   64 B    high exponent nibbles, packed like nib, stored only for overflow blocks
Word i is in block i // 128, so any word decodes from desc, one sm byte, one nibble and maybe one high nibble.
The trailing numel % 128 words of a BF16 tensor and every non-BF16 tensor are stored verbatim.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors import safe_open

from weights import matches, resolve

BLOCK = 128
BLOCK_BYTES = 4 + BLOCK + BLOCK // 2
HIGH_BYTES = BLOCK // 2
CHUNK_WORDS = 1 << 22
FLAG = np.uint32(1 << 31)
COUNTS = ("words", "bf16_words", "blocks", "overflow_blocks", "tail_words", "zero_exponent_words",
          "inf_nan_words", "original_bytes", "encoded_bytes")


def pack(nibbles):
    return (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).astype(np.uint8)


def unpack(packed):
    out = np.empty((len(packed), 2 * packed.shape[1]), np.uint8)
    out[:, 0::2], out[:, 1::2] = packed & 15, packed >> 4
    return out


def encode(words, first_overflow):
    """Encode (n, 128) uint16 words. Overflow blocks get indices first_overflow, first_overflow + 1, ..."""
    exp = ((words >> 7) & 0xFF).astype(np.uint8)
    sm = (((words >> 8) & 0x80) | (words & 0x7F)).astype(np.uint8)
    nonzero = exp != 0
    any_nonzero = nonzero.any(1)
    low = np.where(nonzero, exp, 255).min(1).astype(np.int16)
    high = np.where(nonzero, exp, 0).max(1).astype(np.int16)
    over = any_nonzero & (high - low > 14)
    base = np.where(over | ~any_nonzero, 0, low).astype(np.uint8)
    nib = np.where(nonzero, exp - base[:, None], 15).astype(np.uint8)
    nib[over] = exp[over] & 15
    desc = base.astype(np.uint32)
    desc[over] = FLAG | (np.uint32(first_overflow) + np.arange(over.sum(), dtype=np.uint32))
    return desc, sm, pack(nib), pack(exp[over] >> 4)


def decode(desc, sm, nib, high, first_overflow):
    """Rebuild the uint16 words using only the encoded streams."""
    nib = unpack(nib).astype(np.uint16)
    exp = np.where(nib == 15, 0, nib + (desc & 0xFF).astype(np.uint16)[:, None]).astype(np.uint16)
    over = (desc & FLAG) != 0
    k = (desc[over] & ~FLAG).astype(np.int64) - first_overflow
    exp[over] = nib[over] | (unpack(high)[k].astype(np.uint16) << 4)
    sm = sm.astype(np.uint16)
    return ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)


def chunks(handle, name):
    """Yield flat row-range slices of a tensor, about CHUNK_WORDS elements each."""
    view = handle.get_slice(name)
    shape = view.get_shape()
    if not shape:
        yield handle.get_tensor(name).reshape(-1)
        return
    step = max(1, CHUNK_WORDS // max(1, int(np.prod(shape[1:]))))
    for start in range(0, shape[0], step):
        yield view[start:start + step].reshape(-1)


def probe_tensor(handle, name):
    view = handle.get_slice(name)
    record = dict(name=name, dtype=view.get_dtype(), shape=list(view.get_shape()), **dict.fromkeys(COUNTS, 0))
    bf16 = record["dtype"] == "BF16"
    carry = np.empty(0, np.uint16)
    for tensor in chunks(handle, name):
        record["words"] += tensor.numel()
        record["original_bytes"] += tensor.numel() * tensor.element_size()
        if not bf16:
            continue
        fresh = tensor.view(torch.int16).numpy().view(np.uint16)
        exp = (fresh >> 7) & 0xFF
        record["zero_exponent_words"] += int((exp == 0).sum())
        record["inf_nan_words"] += int((exp == 255).sum())
        words = np.concatenate([carry, fresh])
        full = len(words) // BLOCK * BLOCK
        carry = words[full:].copy()
        blocks = words[:full].reshape(-1, BLOCK)
        if not len(blocks):
            continue
        encoded = encode(blocks, record["overflow_blocks"])
        if not np.array_equal(decode(*encoded, record["overflow_blocks"]), blocks):
            raise AssertionError(f"{name}: decoded words differ from the source")
        record["blocks"] += len(blocks)
        record["overflow_blocks"] += len(encoded[3])
    record["verbatim"] = not bf16
    if bf16:
        record["bf16_words"] = record["words"]
        record["tail_words"] = len(carry)
        record["encoded_bytes"] = (record["blocks"] * BLOCK_BYTES + record["overflow_blocks"] * HIGH_BYTES
                                   + record["tail_words"] * 2)
    else:
        record["encoded_bytes"] = record["original_bytes"]
    return record


def run(model_dir):
    if model_dir is None:
        manifest = json.loads(Path(__file__).with_name("fp16-files.json").read_text())
        folder = Path(resolve(manifest["repo"], manifest["revision"]))
        if not matches(folder, manifest["files"]):
            raise ValueError("Resolved checkpoint does not match fp16-files.json")
        source = dict(repo=manifest["repo"], revision=manifest["revision"], verified_sha256=True)
    else:
        folder = Path(model_dir)
        source = dict(path=str(folder), verified_sha256=False)
    tensors = []
    for shard in sorted(folder.glob("*.safetensors")):
        print(f"probing {shard.name}", file=sys.stderr, flush=True)
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for name in sorted(handle.keys()):
                tensors.append(dict(shard=shard.name, **probe_tensor(handle, name)))
    if not tensors:
        raise ValueError(f"No checkpoint tensors found in {folder}")
    total = {key: sum(t[key] for t in tensors) for key in COUNTS}
    bf16_encoded = total["encoded_bytes"] - sum(t["encoded_bytes"] for t in tensors if t["verbatim"])
    total.update(tensors=len(tensors), verbatim_tensors=sum(t["verbatim"] for t in tensors),
                 bits_per_bf16_word=8 * bf16_encoded / total["bf16_words"] if total["bf16_words"] else None,
                 encoded_to_original=total["encoded_bytes"] / total["original_bytes"] if total["original_bytes"] else None,
                 two_replicas_original_bytes=2 * total["original_bytes"],
                 two_replicas_encoded_bytes=2 * total["encoded_bytes"])
    return dict(source=source, verified_exact=True, chunk_words=CHUNK_WORDS,
                format=dict(block_words=BLOCK, block_bytes=BLOCK_BYTES, overflow_extra_bytes=HIGH_BYTES,
                            max_nonzero_exponent_range=14, zero_exponent_nibble=15, tail="verbatim uint16",
                            non_bf16="verbatim"),
                aggregate=total, tensors=tensors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-dir", help="probe local *.safetensors instead of the pinned checkpoint (testing)")
    args = parser.parse_args()
    report = run(args.model_dir)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["aggregate"], indent=2))
