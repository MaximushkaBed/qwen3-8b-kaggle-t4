"""Isolated batch-1 GEMV microbenchmark over the exact 12-bit BF16 storage of probe_lossless_storage.py.

The packed streams are produced by the probe's own encode() and checked with its decode(). A Triton kernel reads
desc/sm/nib/high/tail, rebuilds every original BF16 word, widens it to FP32 by bitcast (bits << 16) and rounds
it to FP16 with round-to-nearest-even, which is what torch's BF16 -> FP16 conversion produces. FP16 x FP16
products are accumulated in FP32 and the row sums are stored as FP16. Turing (T4, sm_75) needs no BF16 instructions.

Two tile paths share one decoder definition:
  aligned  K % BLOCK_K == 0 and BLOCK_K % 128 == 0: contiguous sm/nib tiles, desc broadcast per 128-word block,
           64-byte high-nibble rows loaded only for overflow blocks (predicated off otherwise)
  generic  any shape: word i = row * K + col is addressed through i >> 7, i, i >> 1 and the verbatim tail
Q, K and V projections of Qwen3-8B all use K = 4096, so they take the aligned path. The generic path is used for
the edge-case tests and is also timed as a comparison.

  self-test  CPU checks (packing round trip, random-access reference decoder, conversion reference, byte
             accounting) for exotic and tail cases; with --interpret the Triton kernels run in the Triton CPU
             interpreter on small tensors, and with a visible GPU they run there.
  bench      one pinned Qwen3-8B layer on a GPU: exactness of every decoded word, error of every timed kernel
             against an FP64 reference, warm median latency of cuBLAS FP16, Triton dense FP16 and Triton packed.

The report covers this kernel alone. It makes no claim about serving throughput, an engine or end-to-end decode.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

if "--interpret" in sys.argv[1:]:
    os.environ["TRITON_INTERPRET"] = "1"  # must be set before triton.jit decorates the kernels

import numpy as np
import torch
import triton
import triton.language as tl

from probe_lossless_storage import BLOCK, BLOCK_BYTES, FLAG, HIGH_BYTES, decode, encode

ENCODE_CHUNK_BLOCKS = 1 << 15
REFERENCE_CHUNK_WORDS = 1 << 22
INDEX = "model.safetensors.index.json"
FP16_MIRRORS = (Path("/kaggle/input/datasets/natmin322/qwen3-8b"), Path("/kaggle/input/qwen3-8b"))  # as weights.py
TENSORS = {"up_proj": "model.layers.{layer}.mlp.up_proj.weight",
           "q_proj": "model.layers.{layer}.self_attn.q_proj.weight"}
CONFIGS = ((1, 1024, 4), (2, 512, 4), (4, 256, 4), (4, 512, 4), (8, 256, 4), (8, 512, 8), (16, 128, 4), (16, 256, 8))
SELF_TEST_CONFIGS = ((4, 128, 4), (2, 256, 4), (8, 64, 4), (1, 1024, 4))


def check(condition, message):
    if not condition:
        raise AssertionError(message)


# ----------------------------------------------------------------------------------------------- packing (CPU)

class Packed:
    """Exact packed streams of a 2-D BF16 tensor, laid out flat like the probe's format."""

    def __init__(self, words, chunk_blocks=ENCODE_CHUNK_BLOCKS):
        check(words.dtype == np.uint16 and words.ndim == 2, "expected a 2-D uint16 array of BF16 words")
        self.shape = tuple(int(n) for n in words.shape)
        flat = np.ascontiguousarray(words).reshape(-1)
        self.n_full = flat.size // BLOCK * BLOCK
        blocks = flat[:self.n_full].reshape(-1, BLOCK)
        parts, overflow = [], 0
        for start in range(0, len(blocks), chunk_blocks):
            chunk = blocks[start:start + chunk_blocks]
            encoded = encode(chunk, overflow)
            check(np.array_equal(decode(*encoded, overflow), chunk), "probe decode() differs from the source")
            parts.append(encoded)
            overflow += len(encoded[3])
        empty = (np.empty(0, np.uint32), np.empty((0, BLOCK), np.uint8), np.empty((0, BLOCK // 2), np.uint8),
                 np.empty((0, BLOCK // 2), np.uint8))
        desc, sm, nib, high = (np.concatenate([p[i] for p in parts]) if parts else empty[i] for i in range(4))
        self.desc, self.sm, self.nib, self.high = desc, sm.reshape(-1), nib.reshape(-1), high.reshape(-1)
        self.tail = flat[self.n_full:].copy()
        self.blocks, self.overflow_blocks = len(desc), overflow

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self.desc, self.sm, self.nib, self.high, self.tail))

    @property
    def worst_case_nbytes(self):
        return self.blocks * (BLOCK_BYTES + HIGH_BYTES) + self.tail.nbytes

    def streams(self):
        return self.desc, self.sm, self.nib, self.high, self.tail

    def device(self, device):
        def put(array, view, minimum):
            if array.size < minimum:  # placeholders keep pointers valid; all loads from them are masked off
                array = np.concatenate([array, np.zeros(minimum - array.size, array.dtype)])
            return torch.from_numpy(np.ascontiguousarray(array).view(view)).to(device)
        return dict(desc=put(self.desc, np.int32, 1), sm=put(self.sm, np.uint8, 1), nib=put(self.nib, np.uint8, 1),
                    high=put(self.high, np.uint8, BLOCK // 2), tail=put(self.tail, np.int16, 1),
                    n=self.shape[0], k=self.shape[1], n_full=self.n_full)


def reference_words(p, idx):
    """Random-access CPU decoder with the kernel's addressing: desc[i >> 7], sm[i], nib[i >> 1], high[k*64 + j/2]."""
    idx = np.asarray(idx, np.int64)
    out = np.empty(idx.shape, np.uint16)
    inside = idx < p.n_full
    i = idx[inside]
    d = p.desc[i >> 7].astype(np.int64)
    sm = p.sm[i].astype(np.int64)
    shift = (i & 1) * 4
    nib = (p.nib[i >> 1].astype(np.int64) >> shift) & 15
    over = (d & int(FLAG)) != 0
    exp = np.where(nib == 15, 0, nib + (d & 0xFF))
    if over.any():
        k = d[over] & 0x7FFFFFFF
        high = (p.high[k * 64 + ((i[over] & 127) >> 1)].astype(np.int64) >> shift[over]) & 15
        exp[over] = nib[over] | (high << 4)
    out[inside] = (((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)).astype(np.uint16)
    out[~inside] = p.tail[idx[~inside] - p.n_full]
    return out


def verify_packed(p, words):
    """Raise unless the probe's accounting holds and every word decodes exactly through the flat addressing."""
    check(p.nbytes == p.blocks * BLOCK_BYTES + p.overflow_blocks * HIGH_BYTES + p.tail.size * 2,
          "packed byte count differs from the probe's formula")
    flat = words.reshape(-1)
    for start in range(0, flat.size, REFERENCE_CHUNK_WORDS):
        stop = min(flat.size, start + REFERENCE_CHUNK_WORDS)
        check(np.array_equal(reference_words(p, np.arange(start, stop)), flat[start:stop]),
              f"random-access decode differs from the source in words {start}..{stop}")


def torch_fp16(words):
    """The reference: torch's own BF16 -> FP16 conversion on CPU."""
    return torch.from_numpy(np.ascontiguousarray(words).view(np.int16)).view(torch.bfloat16).to(torch.float16)


def numpy_fp16(words):
    """Independent cross-check: exact widening to FP32, then NumPy's round-to-nearest-even FP16 cast."""
    with np.errstate(over="ignore"):  # finite BF16 above the FP16 range becomes Inf, as intended
        return torch.from_numpy((words.astype(np.uint32) << 16).view(np.float32).astype(np.float16))


def same_bits(a, b):
    """Elementwise bit equality, except that any NaN matches any NaN (payloads differ between CPU and CUDA)."""
    return (a.view(torch.int16) == b.view(torch.int16)) | (torch.isnan(a) & torch.isnan(b))


def conversion_counts(words, w16):
    bf = torch.from_numpy(np.ascontiguousarray(words).view(np.int16)).view(torch.bfloat16)
    finite_bf = torch.isfinite(bf)
    return dict(fp16_overflow_to_inf=int((finite_bf & torch.isinf(w16)).sum()),
                nonzero_to_zero=int(((bf != 0) & finite_bf & (w16 == 0)).sum()),
                to_fp16_subnormal=int(((w16 != 0) & (w16.abs() < 2.0 ** -14)).sum()),
                nan=int(torch.isnan(bf).sum()), inf=int(torch.isinf(bf).sum()))


# ----------------------------------------------------------------------------------------------- Triton kernels

@triton.jit
def _to_fp16(bits):
    # bits: int32 holding a BF16 word in its low half. BF16 -> FP32 is exact; FP32 -> FP16 rounds to nearest even.
    return (bits << 16).to(tl.float32, bitcast=True).to(tl.float16)


@triton.jit
def _generic_words(desc_ptr, sm_ptr, nib_ptr, high_ptr, tail_ptr, idx, mask, n_full):
    inside = idx < n_full
    m = mask & inside
    d = tl.load(desc_ptr + (idx >> 7), mask=m, other=0)
    sm = tl.load(sm_ptr + idx, mask=m, other=0).to(tl.int32)
    shift = (idx & 1).to(tl.int32) * 4
    nib = (tl.load(nib_ptr + (idx >> 1), mask=m, other=0).to(tl.int32) >> shift) & 15
    over = d < 0
    hi = tl.load(high_ptr + (d & 0x7FFFFFFF).to(tl.int64) * 64 + ((idx & 127) >> 1), mask=m & over, other=0)
    hi = (hi.to(tl.int32) >> shift) & 15
    exp = tl.where(over, nib | (hi << 4), tl.where(nib == 15, 0, nib + (d & 0xFF)))
    bits = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)
    tail = tl.load(tail_ptr + (idx - n_full), mask=mask & (idx >= n_full), other=0).to(tl.int32) & 0xFFFF
    return tl.where(inside, bits, tail)


@triton.jit
def _aligned_words(desc_ptr, sm_ptr, nib_ptr, high_ptr, rows64, row_ok, k0, K,
                   BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # Requires K % BLOCK_K == 0 and BLOCK_K % 128 == 0, so every 128-word block lies inside one row of the tile.
    cols = k0 + tl.arange(0, BLOCK_K)
    m = tl.broadcast_to(row_ok[:, None], (BLOCK_N, BLOCK_K))
    sm = tl.load(sm_ptr + rows64[:, None] * K + cols[None, :], mask=m, other=0).to(tl.int32)
    halves = k0 // 2 + tl.arange(0, BLOCK_K // 2)
    nb = tl.load(nib_ptr + rows64[:, None] * (K // 2) + halves[None, :], mask=row_ok[:, None], other=0)
    nb = nb.to(tl.int32)
    nib = tl.interleave(nb & 15, nb >> 4)
    blocks = k0 // 128 + tl.arange(0, BLOCK_K // 128)
    d = tl.load(desc_ptr + rows64[:, None] * (K // 128) + blocks[None, :], mask=row_ok[:, None], other=0)
    over = d < 0
    hmask = tl.broadcast_to(over[:, :, None], (BLOCK_N, BLOCK_K // 128, 64))
    hb = tl.load(high_ptr + (d & 0x7FFFFFFF).to(tl.int64)[:, :, None] * 64 + tl.arange(0, 64)[None, None, :],
                 mask=hmask, other=0)
    hb = tl.reshape(hb, (BLOCK_N, BLOCK_K // 2)).to(tl.int32)
    hi = tl.interleave(hb & 15, hb >> 4)
    base = tl.reshape(tl.broadcast_to((d & 0xFF)[:, :, None], (BLOCK_N, BLOCK_K // 128, 128)), (BLOCK_N, BLOCK_K))
    overw = tl.reshape(tl.broadcast_to(over[:, :, None], (BLOCK_N, BLOCK_K // 128, 128)), (BLOCK_N, BLOCK_K))
    exp = tl.where(overw, nib | (hi << 4), tl.where(nib == 15, 0, nib + base))
    return ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)


@triton.jit
def _decode_kernel(out_ptr, desc_ptr, sm_ptr, nib_ptr, high_ptr, tail_ptr, N, K, n_full,
                   RAW: tl.constexpr, ALIGNED: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    k0 = tl.program_id(1) * BLOCK_K
    cols = k0 + tl.arange(0, BLOCK_K)
    row_ok = rows < N
    rows64 = rows.to(tl.int64)
    mask = row_ok[:, None] & (cols < K)[None, :]
    idx = rows64[:, None] * K + cols[None, :]
    if ALIGNED:
        bits = _aligned_words(desc_ptr, sm_ptr, nib_ptr, high_ptr, rows64, row_ok, k0, K, BLOCK_N, BLOCK_K)
    else:
        bits = _generic_words(desc_ptr, sm_ptr, nib_ptr, high_ptr, tail_ptr, idx, mask, n_full)
    if RAW:
        tl.store(out_ptr + idx, bits.to(tl.int16), mask=mask)
    else:
        tl.store(out_ptr + idx, _to_fp16(bits), mask=mask)


@triton.jit
def _gemv_kernel(x_ptr, y_ptr, w_ptr, desc_ptr, sm_ptr, nib_ptr, high_ptr, tail_ptr, N, K, n_full,
                 PACKED: tl.constexpr, EVEN_K: tl.constexpr, ALIGNED: tl.constexpr,
                 BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    row_ok = rows < N
    rows64 = rows.to(tl.int64)
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        if EVEN_K:
            x = tl.load(x_ptr + cols)
            mask = tl.broadcast_to(row_ok[:, None], (BLOCK_N, BLOCK_K))
        else:
            x = tl.load(x_ptr + cols, mask=cols < K, other=0.0)
            mask = row_ok[:, None] & (cols < K)[None, :]
        if PACKED:
            if ALIGNED:
                bits = _aligned_words(desc_ptr, sm_ptr, nib_ptr, high_ptr, rows64, row_ok, k0, K, BLOCK_N, BLOCK_K)
            else:
                bits = _generic_words(desc_ptr, sm_ptr, nib_ptr, high_ptr, tail_ptr,
                                      rows64[:, None] * K + cols[None, :], mask, n_full)
            w = _to_fp16(bits)
        else:
            w = tl.load(w_ptr + rows64[:, None] * K + cols[None, :], mask=mask, other=0.0)
        acc += w.to(tl.float32) * x.to(tl.float32)[None, :]
    tl.store(y_ptr + rows, tl.sum(acc, axis=1).to(tl.float16), mask=row_ok)


def is_aligned(dev, block_k):
    return dev["k"] % block_k == 0 and block_k % BLOCK == 0 and dev["n_full"] == dev["n"] * dev["k"]


def triton_decode(dev, block_n, block_k, raw, generic=False):
    n, k = dev["n"], dev["k"]
    out = torch.empty((n, k), dtype=torch.int16 if raw else torch.float16, device=dev["sm"].device)
    grid = (triton.cdiv(n, block_n), triton.cdiv(k, block_k))
    _decode_kernel[grid](out, dev["desc"], dev["sm"], dev["nib"], dev["high"], dev["tail"], n, k, dev["n_full"],
                         RAW=raw, ALIGNED=is_aligned(dev, block_k) and not generic, BLOCK_N=block_n, BLOCK_K=block_k)
    return out


def triton_gemv(x, y, config, dev=None, dense=None, generic=False):
    block_n, block_k, warps = config
    if dev is not None:
        n, k, n_full = dev["n"], dev["k"], dev["n_full"]
        packed = (dev["desc"], dev["sm"], dev["nib"], dev["high"], dev["tail"])
        aligned, w = is_aligned(dev, block_k) and not generic, x
    else:
        (n, k), n_full, packed, aligned, w = dense.shape, 0, (x,) * 5, False, dense
    _gemv_kernel[(triton.cdiv(n, block_n),)](x, y, w, *packed, n, k, n_full, PACKED=dev is not None,
                                              EVEN_K=k % block_k == 0, ALIGNED=aligned, BLOCK_N=block_n,
                                              BLOCK_K=block_k, num_warps=warps)
    return y


# ----------------------------------------------------------------------------------------------- numerics

def exact_reference(w16, x, rows=1024):
    """FP64 sums of the FP16 products and of their magnitudes. Products are exact; FP64 rounding is negligible."""
    n = w16.shape[0]
    ref = torch.empty(n, dtype=torch.float64, device=w16.device)
    mag = torch.empty_like(ref)
    xd = x.double()
    for s in range(0, n, rows):
        wd = w16[s:s + rows].double()
        ref[s:s + rows], mag[s:s + rows] = wd @ xd, wd.abs() @ xd.abs()
    return ref, mag


def ordered(h):
    b = h.view(torch.int16).int()
    return torch.where(b < 0, -(b & 0x7FFF), b & 0x7FFF)


def error_stats(y, ref, mag, k):
    """Error of an FP16 output against the FP64 reference and the a-priori bound of FP32 accumulation.

    bound = gamma*|w||x| + 2^-11 (|ref| + gamma*|w||x|) + 2^-25, gamma = 1.01 K 2^-24, for any summation order.
    """
    finite = torch.isfinite(ref) & torch.isfinite(mag)
    y64, gamma = y.double(), 1.01 * k * 2.0 ** -24
    err = (y64 - ref).abs()
    bound = gamma * mag + 2.0 ** -11 * (ref.abs() + gamma * mag) + 2.0 ** -25
    rounded = ref.to(torch.float16)
    sel = finite & torch.isfinite(y64)
    ratio = (err / bound)[finite]
    return dict(rows=int(ref.numel()), nonfinite_reference_rows=int((~finite).sum()),
                nonfinite_output_rows_where_reference_finite=int((finite & ~torch.isfinite(y64)).sum()),
                max_abs_err=float(err[sel].max()) if sel.any() else None,
                mean_abs_err=float(err[sel].mean()) if sel.any() else None,
                max_err_over_bound=float(ratio.max()) if ratio.numel() else None,
                max_rel_err_to_abs_sum=float((err / mag.clamp_min(1e-300))[sel].max()) if sel.any() else None,
                equal_to_fp16_of_reference=float(same_bits(y, rounded)[finite].float().mean()) if finite.any() else None,
                max_fp16_ulp_from_reference=int((ordered(y) - ordered(rounded)).abs()[sel].max()) if sel.any() else None)


def within_bound(stats):
    return (stats["nonfinite_output_rows_where_reference_finite"] == 0
            and (stats["max_err_over_bound"] is None or stats["max_err_over_bound"] <= 1.0))


def vectors(k, seed):
    gen = torch.Generator().manual_seed(seed)
    out = {"normal": torch.randn(k, generator=gen).half(), "uniform_positive": torch.rand(k, generator=gen).half()}
    for j in sorted({0, k // 2 + 1, k - 1} & set(range(k))):
        hot = torch.zeros(k, dtype=torch.float16)
        hot[j] = 1
        out[f"onehot_{j}"] = hot
    return out


def onehot_exact(y, w16, name):
    col = w16[:, int(name.removeprefix("onehot_"))]
    return bool(((y.float() == col.float()) | (torch.isnan(y) & torch.isnan(col))).all())  # +0 == -0 by design


def check_kernels(dev, w16, xs, configs, label, generic_too=True):
    """Run every packed/dense Triton GEMV config on every vector; raise on any bound or one-hot violation."""
    results = []
    k = w16.shape[1]
    refs = {name: exact_reference(w16, x) for name, x in xs.items() if not name.startswith("onehot_")}
    variants = [("triton_dense", False), ("triton_packed", False)] + ([("triton_packed_generic", True)]
                                                                      if generic_too else [])
    for config in configs:
        for vname, x in xs.items():
            outs = {}
            for kind, generic in variants:
                if kind == "triton_packed_generic" and not is_aligned(dev, config[1]):
                    continue  # identical to triton_packed for this config
                y = torch.empty(w16.shape[0], dtype=torch.float16, device=w16.device)
                if kind == "triton_dense":
                    triton_gemv(x, y, config, dense=w16)
                else:
                    triton_gemv(x, y, config, dev=dev, generic=generic)
                outs[kind] = y
                row = dict(kernel=kind, config=list(config), vector=vname)
                if vname.startswith("onehot_"):
                    row["onehot_exact"] = onehot_exact(y, w16, vname)
                    check(row["onehot_exact"], f"{label}: {kind} {config} {vname} differs from the decoded column")
                else:
                    row.update(error_stats(y, *refs[vname], k))
                    check(within_bound(row), f"{label}: {kind} {config} {vname} exceeds the FP32 error bound: {row}")
                results.append(row)
            packed_equal = bool(same_bits(outs["triton_packed"], outs["triton_dense"]).all())
            results.append(dict(kernel="triton_packed_vs_dense_bitwise", config=list(config), vector=vname,
                                equal=packed_equal))
    return results


# ----------------------------------------------------------------------------------------------- self-test

def bf16_words(values):
    return torch.from_numpy(np.asarray(values, np.float32)).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)


def boundary_blocks(rng):
    rows = []
    def block(exponents, signs=None, mant=None):
        e = np.resize(np.asarray(exponents, np.uint16), BLOCK)
        s = rng.integers(0, 2, BLOCK).astype(np.uint16) if signs is None else np.full(BLOCK, signs, np.uint16)
        m = rng.integers(0, 128, BLOCK).astype(np.uint16) if mant is None else np.full(BLOCK, mant, np.uint16)
        rows.append((s << 15) | (e << 7) | m)
    block([0], signs=0, mant=0)                    # +0 only
    block([0], signs=1, mant=0)                    # -0 only
    block([0])                                     # zeros and BF16 subnormals only: base 0, every nibble 15
    for base in (1, 100, 112, 240, 241):
        block(list(range(base, base + 15)) + [0])  # range exactly 14: not an overflow block
        block(list(range(base, min(base + 16, 256))) + [0])  # range 15 (or 14 at 241 with Inf/NaN)
    block([1, 255, 0, 127])                        # Inf/NaN with tiny exponents: overflow, high nibble 15
    block([0x7F, 0x8F, 0x9F, 0x0F, 0xFF, 1])       # overflow block whose low nibbles are 15
    block([142, 143, 102, 103, 104, 0])            # FP16 overflow and underflow edges
    return np.stack(rows)


def self_test_cases():
    rng = np.random.default_rng(1234)
    every = np.arange(1 << 16, dtype=np.uint32).astype(np.uint16)
    shuffled = rng.permutation(every)
    cases = [("all_bf16_words_ordered", every.reshape(512, 128), False),
             ("all_bf16_words_shuffled", shuffled.reshape(256, 256), False),
             ("boundary_blocks", boundary_blocks(rng), False)]
    for shape in ((1, 5), (3, 100), (7, 129), (130, 3), (2, 127), (1, 128), (4, 130)):
        cases.append((f"tail_{shape[0]}x{shape[1]}", shuffled[:shape[0] * shape[1]].reshape(shape), False))

    def qwen_like(shape):
        w = rng.standard_normal(shape).astype(np.float32) * 0.02
        flat = w.reshape(-1)
        flat[::97] *= 300.0                         # outliers widen some blocks past 14 exponent steps
        flat[5::211] = 3e-38                        # tiny normals force overflow blocks; FP16 rounds them to 0
        flat[7::53] = 0.0
        flat[11::389] = -0.0
        words = bf16_words(w)
        words.reshape(-1)[13::401] = 0x0001         # BF16 subnormal
        return words
    for shape in ((6, 512), (5, 100), (3, 129), (130, 3), (1, 5), (9, 256), (17, 384)):
        cases.append((f"qwen_like_{shape[0]}x{shape[1]}", qwen_like(shape), True))
    return cases


def self_test(args):
    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    device = "cpu" if interpret else ("cuda" if torch.cuda.is_available() else None)
    summary = dict(triton=triton.__version__, torch=torch.__version__, triton_device=device,
                   triton_interpreter=interpret, cases=[])
    for name, words, finite in self_test_cases():
        p = Packed(words)
        verify_packed(p, words)
        chunked = Packed(words, chunk_blocks=3)
        check(all(np.array_equal(a, b) for a, b in zip(p.streams(), chunked.streams())),
              f"{name}: chunked encoding differs from one-shot encoding")
        w16 = torch_fp16(words)
        alt = numpy_fp16(words)
        check(bool(same_bits(w16, alt).all()), f"{name}: torch and NumPy BF16 -> FP16 conversions disagree")
        row = dict(name=name, shape=list(words.shape), blocks=p.blocks, overflow_blocks=p.overflow_blocks,
                   tail_words=int(p.tail.size), packed_bytes=p.nbytes, conversion=conversion_counts(words, w16),
                   cpu="pass")
        if device is not None:
            dev = p.device(device)
            src = torch.from_numpy(words.view(np.int16)).to(device)
            ref = w16.to(device)
            decoded = 0
            for block_n, block_k, _ in SELF_TEST_CONFIGS:
                for generic in (False, True):
                    raw = triton_decode(dev, block_n, block_k, raw=True, generic=generic)
                    check(torch.equal(raw, src), f"{name}: Triton words differ ({block_n}, {block_k}, {generic})")
                    fp = triton_decode(dev, block_n, block_k, raw=False, generic=generic)
                    check(bool(same_bits(fp, ref).all()),
                          f"{name}: Triton FP16 differs from torch ({block_n}, {block_k}, {generic})")
                    decoded += 1
            row["triton_decode_runs"] = decoded
            if finite:
                xs = {n: x.to(device) for n, x in vectors(words.shape[1], args.seed).items()}
                gemv = check_kernels(dev, ref, xs, SELF_TEST_CONFIGS, name)
                row["triton_gemv_checks"] = len(gemv)
                row["packed_equals_dense_bitwise"] = all(r["equal"] for r in gemv if "equal" in r)
                row["max_err_over_bound"] = max(r.get("max_err_over_bound") or 0 for r in gemv)
            row["triton"] = "pass"
        else:
            row["triton"] = "skipped: no CUDA device and --interpret not given"
        summary["cases"].append(row)
        print(f"{name}: cpu pass, triton {row['triton']}", file=sys.stderr, flush=True)
    check(any(c["overflow_blocks"] for c in summary["cases"]), "no overflow blocks exercised")
    check(any(c["tail_words"] for c in summary["cases"]), "no tail words exercised")
    print(json.dumps(summary, indent=2))
    return summary


# ----------------------------------------------------------------------------------------------- GPU benchmark

def nvidia_smi():
    fields = "name,driver_version,pstate,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,power.draw,temperature.gpu"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=30)
        return dict(fields=fields, rows=out.stdout.strip().splitlines(), returncode=out.returncode)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(error=type(exc).__name__)


def locate(names, model_dir):
    """Find the shards holding `names`, verifying index and shards against fp16-files.json."""
    from weights import matches

    manifest = json.loads(Path(__file__).with_name("fp16-files.json").read_text())
    pinned = dict(repo=manifest["repo"], revision=manifest["revision"])

    def needed(folder):
        index = json.loads((folder / INDEX).read_text())["weight_map"]
        missing = [n for n in names if n not in index]
        if missing:
            raise KeyError(f"{folder / INDEX} lacks {missing}")
        return [INDEX] + sorted({index[n] for n in names})

    def subset(files):
        return {f: manifest["files"][f] for f in files}

    if model_dir is not None:
        folder = Path(model_dir)
        files = needed(folder)
        verified = all(f in manifest["files"] for f in files) and matches(folder, subset(files))
        return folder, dict(path=str(folder), files=files, verified_sha256=verified, **pinned)
    for folder in FP16_MIRRORS:
        if (folder / INDEX).is_file() and matches(folder, subset([INDEX])):
            files = needed(folder)
            if matches(folder, subset(files)):
                return folder, dict(mirror=str(folder), files=files, verified_sha256=True, **pinned)
    from huggingface_hub import hf_hub_download  # anonymous download of the pinned public revision
    folder = Path(hf_hub_download(manifest["repo"], INDEX, revision=manifest["revision"], token=False)).parent
    check(matches(folder, subset([INDEX])), "downloaded index differs from fp16-files.json")
    files = needed(folder)
    for f in files[1:]:
        hf_hub_download(manifest["repo"], f, revision=manifest["revision"], token=False)
    check(matches(folder, subset(files)), "downloaded shards differ from fp16-files.json")
    return folder, dict(downloaded=str(folder), files=files, verified_sha256=True, **pinned)


def timed(variants, warmup, inner, repeats):
    """Warm medians of `inner` back-to-back launches, sampled round-robin across variants to share clock drift."""
    for fn in variants.values():
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()
    samples = {name: [] for name in variants}
    for _ in range(repeats):
        for name, fn in variants.items():
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(inner):
                fn()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000.0 / inner)
    out = {}
    for name, s in samples.items():
        q = statistics.quantiles(s, n=10)
        out[name] = dict(median_us=statistics.median(s), p10_us=q[0], p90_us=q[-1], min_us=min(s), max_us=max(s),
                         samples=len(s), launches_per_sample=inner)
    return out


def bench_tensor(handle, name, args, configs):
    t = handle.get_tensor(name)
    check(t.dtype == torch.bfloat16 and t.dim() == 2, f"{name}: expected a 2-D BF16 tensor, got {t.dtype} {t.shape}")
    words = t.contiguous().view(torch.int16).numpy().view(np.uint16)
    n, k = words.shape
    started = time.perf_counter()
    p = Packed(words)
    encode_s = time.perf_counter() - started
    verify_packed(p, words)
    verify_s = time.perf_counter() - started - encode_s
    w16_cpu = torch_fp16(words)
    record = dict(name=name, shape=[n, k], cpu_encode_s=encode_s, cpu_verify_s=verify_s,
                  format=dict(blocks=p.blocks, overflow_blocks=p.overflow_blocks,
                              overflow_block_fraction=p.overflow_blocks / p.blocks if p.blocks else None,
                              tail_words=int(p.tail.size)),
                  bytes=dict(bf16_original=words.nbytes, fp16_dense=n * k * 2, packed_actual=p.nbytes,
                             packed_worst_case_all_overflow=p.worst_case_nbytes,
                             packed_bits_per_word=8 * p.nbytes / words.size,
                             packed_to_fp16=p.nbytes / (n * k * 2)),
                  conversion=conversion_counts(words, w16_cpu))

    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()
    dev = p.device("cuda")
    w16 = w16_cpu.cuda()
    record["gpu_memory"] = dict(baseline_allocated=base_alloc, packed_streams_allocated=sum(
        v.numel() * v.element_size() for v in dev.values() if torch.is_tensor(v)), fp16_dense_allocated=w16.nbytes)

    # Exactness of every word and every FP16 value on the GPU, for both tile paths.
    src = torch.from_numpy(words.view(np.int16)).cuda()
    exact = []
    for block_n, block_k in ((8, 256), (4, 512)):
        for generic in (False, True):
            raw = triton_decode(dev, block_n, block_k, raw=True, generic=generic)
            check(torch.equal(raw, src), f"{name}: Triton words differ from the checkpoint ({block_n}, {block_k})")
            del raw
            fp = triton_decode(dev, block_n, block_k, raw=False, generic=generic)
            check(bool(same_bits(fp, w16).all()), f"{name}: Triton FP16 differs from torch CPU ({block_n}, {block_k})")
            del fp
            exact.append(dict(block_n=block_n, block_k=block_k, path="generic" if generic else
                              ("aligned" if is_aligned(dev, block_k) else "generic"), words_exact=True,
                              fp16_equal_to_torch_cpu=True))
    del src
    torch_cuda = t.cuda().to(torch.float16)
    record["exactness"] = dict(triton_decode=exact, words_checked=int(words.size),
                               torch_cuda_conversion_equal_to_cpu=bool(same_bits(torch_cuda, w16).all()))
    del torch_cuda

    # Numerical checks of every timed kernel, on deterministic vectors.
    xs = {vn: x.cuda() for vn, x in vectors(k, args.seed).items()}
    record["triton_checks"] = check_kernels(dev, w16, xs, configs, name)
    cublas = []
    for vn, x in xs.items():
        y = torch.nn.functional.linear(x.view(1, k), w16).view(n)
        row = dict(kernel="torch_fp16_dense_linear", vector=vn)
        if vn.startswith("onehot_"):
            row["onehot_exact"] = onehot_exact(y, w16, vn)
        else:
            row.update(error_stats(y, *exact_reference(w16, x), k))
            row["within_fp32_accumulation_bound"] = within_bound(row)
        cublas.append(row)
    record["torch_checks"] = cublas  # reported only: cuBLAS may legitimately use reduced-precision reductions

    # Timing.
    x = xs["normal"]
    out = {}
    variants = {"torch_fp16_dense_linear": lambda: torch.nn.functional.linear(x.view(1, k), w16)}
    paths = {"torch_fp16_dense_linear": "cuBLAS via torch.nn.functional.linear"}
    for config in configs:
        tag = "x".join(map(str, config))
        for kind, kw in (("triton_dense", dict(dense=w16)), ("triton_packed", dict(dev=dev)),
                         ("triton_packed_generic", dict(dev=dev, generic=True))):
            if kind == "triton_packed_generic" and not is_aligned(dev, config[1]):
                continue
            y = out.setdefault((kind, tag), torch.empty(n, dtype=torch.float16, device="cuda"))
            variants[f"{kind}[{tag}]"] = lambda y=y, config=config, kw=kw: triton_gemv(x, y, config, **kw)
            paths[f"{kind}[{tag}]"] = ("dense fp16" if kind == "triton_dense" else
                                       "aligned" if is_aligned(dev, config[1]) and not kw.get("generic") else "generic")
    smi_before = nvidia_smi()
    timing = timed(variants, args.warmup, args.inner, args.repeats)
    smi_after = nvidia_smi()
    moved = {"torch_fp16_dense_linear": n * k * 2, "triton_dense": n * k * 2, "triton_packed": p.nbytes,
             "triton_packed_generic": p.nbytes}
    for vname, row in timing.items():
        kind = vname.split("[")[0]
        row["path"] = paths[vname]
        row["weight_bytes"] = moved[kind]
        row["weight_gb_per_s_at_median"] = moved[kind] / (row["median_us"] * 1e-6) / 1e9
    best = {}
    for vname, row in timing.items():
        kind = vname.split("[")[0]
        if kind not in best or row["median_us"] < timing[best[kind]]["median_us"]:
            best[kind] = vname
    packed = timing[best["triton_packed"]]["median_us"]
    record["timing"] = dict(variants=timing, best=best, nvidia_smi_before=smi_before, nvidia_smi_after=smi_after,
                            packed_best_over_torch_dense=timing[best["torch_fp16_dense_linear"]]["median_us"] / packed,
                            packed_best_over_triton_dense_best=timing[best["triton_dense"]]["median_us"] / packed)
    record["gpu_memory"]["peak_allocated"] = torch.cuda.max_memory_allocated()
    del dev, w16, xs, variants, out
    torch.cuda.empty_cache()
    return record


def parse_config(text):
    block_n, block_k, warps = (int(v) for v in text.split(","))
    check(all(v > 0 and v & (v - 1) == 0 for v in (block_n, block_k)), "BLOCK_N and BLOCK_K must be powers of two")
    return block_n, block_k, warps


def bench(args):
    from launch import STATE
    from safetensors import safe_open

    if args.warmup < 0 or args.inner < 1 or args.repeats < 2:
        raise ValueError("Use at least one timed launch and two repeats, with a nonnegative warmup")
    if STATE.exists():
        raise RuntimeError("Stop the active server workload before running the microbenchmark")
    if os.environ.get("TRITON_INTERPRET") == "1" or not torch.cuda.is_available():
        raise RuntimeError("bench needs a CUDA GPU and compiled Triton; use self-test on CPU")
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists; choose a new path")
    configs = tuple(args.config) if args.config else CONFIGS
    names = [TENSORS[t].format(layer=args.layer) for t in args.tensors]
    folder, source = locate(names, args.model_dir)
    index = json.loads((folder / INDEX).read_text())["weight_map"]
    props = torch.cuda.get_device_properties(0)
    report = dict(
        kind="isolated batch-1 GEMV microbenchmark of exact packed BF16 weights; not a serving measurement",
        scope=["one projection, one launch at a time, warm caches for x; no engine, no TP, no attention",
               "latency per launch includes launch overhead averaged over back-to-back launches",
               "GPU clocks are not pinned; see nvidia_smi samples around the timed region",
               "FP16 rounding of the BF16 weights is identical for every kernel and is reported, not hidden"],
        environment=dict(gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                         sm_count=props.multi_processor_count, total_memory=props.total_memory,
                         torch=torch.__version__, cuda=torch.version.cuda, triton=triton.__version__,
                         numpy=np.__version__, python=platform.python_version(), nvidia_smi=nvidia_smi()),
        source=source,
        settings=dict(layer=args.layer, tensors=names, seed=args.seed, warmup=args.warmup, inner=args.inner,
                      repeats=args.repeats, configs=[list(c) for c in configs],
                      conversion="BF16 bits << 16 bitcast to FP32, round-to-nearest-even to FP16",
                      accumulation="FP32 per program over BLOCK_K lanes, FP16 output",
                      reference="FP64 sum of exact FP16 products", timing="CUDA events, round-robin, warm"),
        tensors=[])
    for name in names:
        print(f"benchmarking {name}", file=sys.stderr, flush=True)
        with safe_open(folder / index[name], framework="pt", device="cpu") as handle:
            report["tensors"].append(bench_tensor(handle, name, args, configs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for t in report["tensors"]:
        best = t["timing"]["best"]
        print(f"{t['name']} {t['shape']} {t['bytes']['packed_bits_per_word']:.3f} bits/word, "
              f"{t['format']['overflow_blocks']} overflow blocks", file=sys.stderr)
        for kind, vname in best.items():
            row = t["timing"]["variants"][vname]
            print(f"  {vname:40s} median {row['median_us']:9.1f} us  {row['weight_gb_per_s_at_median']:7.1f} GB/s",
                  file=sys.stderr)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    test = sub.add_parser("self-test", help="CPU reference checks; Triton kernels too with --interpret or a GPU")
    test.add_argument("--interpret", action="store_true", help="run the Triton kernels in the Triton CPU interpreter")
    test.add_argument("--seed", type=int, default=0)
    run = sub.add_parser("bench", help="GPU microbenchmark on one pinned Qwen3-8B layer")
    run.add_argument("--out", type=Path, required=True, help="new JSON report path")
    run.add_argument("--model-dir", help="local checkpoint folder; hashes are recorded, not required")
    run.add_argument("--layer", type=int, default=18)
    run.add_argument("--tensors", nargs="+", choices=sorted(TENSORS), default=["up_proj", "q_proj"])
    run.add_argument("--config", type=parse_config, action="append", help="BLOCK_N,BLOCK_K,num_warps (repeatable)")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--warmup", type=int, default=20)
    run.add_argument("--inner", type=int, default=10)
    run.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    if args.command == "self-test":
        self_test(args)
    else:
        bench(args)
