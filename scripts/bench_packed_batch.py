"""Small-batch (1..16 rows) diagnostic of the exact packed BF16 storage against dense FP16 torch linear.

Reuses Packed, the tile decoders and the numerics of bench_packed_linear.py. One Triton kernel computes
y[M, N] = x[M, K] @ W[N, K]^T for M <= 16: each program owns BLOCK_N weight rows and all M input rows, so every
weight tile is loaded and decoded ONCE per K step and multiplied against every input row from registers
(an explicit broadcast-and-reduce; Triton 3.x lowers tl.dot to FMA on sm_75 anyway, padding M to 16).
FP16 x FP16 products are exact in FP32, K sums accumulate in FP32, y is stored as FP16. The same kernel with
PACKED=False reads a dense FP16 copy and serves as a decode-free control.

Shapes are tensor-parallel rank 0 of TP=2, all from one layer of the pinned Qwen3-8B checkpoint, fused the way
vLLM shards them:
  qkv_proj      cat(q[:2048], k[:512], v[:512])     3072 x 4096   (column parallel, output rows)
  gate_up_proj  cat(gate[:6144], up[:6144])        12288 x 4096   (column parallel, output rows)
  down_proj     down[:, :6144]                      4096 x 6144   (row parallel, input columns)

  self-test    CPU/GPU checks on small shapes (tails, overflow blocks, generic path, non-power-of-two M, rank
               slicing); --interpret runs the kernel in the Triton CPU interpreter
  compile-sm75 offline cross-compile of every benchmark specialization for sm_75 (no GPU needed): registers,
               spills, shared memory, PTX FMA counts
  bench        one T4: decode exactness, per shape/batch error vs an FP64 reference and difference vs stock
               torch linear, warm medians (CUDA events, round-robin)

Scope: one projection at a time, no engine, no communication; not a serving measurement.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

if "--interpret" in sys.argv[1:]:
    os.environ["TRITON_INTERPRET"] = "1"  # must be set before triton.jit decorates the kernels

import numpy as np
import torch
import triton
import triton.language as tl

from bench_packed_linear import (INDEX, Packed, _aligned_words, _generic_words, _to_fp16, check, error_stats,
                                 is_aligned, locate, nvidia_smi, ordered, same_bits, self_test_cases, timed,
                                 torch_fp16, triton_decode, within_bound)

TP, RANK = 2, 0
BATCHES = (1, 2, 4, 8, 16)
MAX_ROWS = 16
# Full Qwen3-8B projection shapes (out, in) and the fused per-rank weights: (part, shard dim) in vLLM order.
FULL = {"q_proj": (4096, 4096), "k_proj": (1024, 4096), "v_proj": (1024, 4096),
        "gate_proj": (12288, 4096), "up_proj": (12288, 4096), "down_proj": (4096, 12288)}
MODULE = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn",
          "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}
FUSED = {"gate_up_proj": (("gate_proj", 0), ("up_proj", 0)),
         "qkv_proj": (("q_proj", 0), ("k_proj", 0), ("v_proj", 0)),
         "down_proj": (("down_proj", 1),)}
EXPECTED = {"gate_up_proj": (12288, 4096), "qkv_proj": (3072, 4096), "down_proj": (4096, 6144)}
# (BLOCK_N, BLOCK_K, num_warps) per batch tile BLOCK_M, picked with compile-sm75 under Triton 3.5.1: no stack or
# local memory and <= 128 registers per thread. The product tile BLOCK_M x BLOCK_N x BLOCK_K shrinks as M grows.
CONFIGS = {1: ((8, 512, 4), (16, 256, 4), (16, 256, 8)),
           2: ((8, 512, 4), (16, 256, 4), (16, 256, 8)),
           4: ((8, 256, 8), (16, 128, 8), (4, 512, 4)),
           8: ((4, 256, 8), (8, 128, 8), (16, 128, 8)),
           16: ((4, 128, 4), (8, 128, 8), (4, 256, 8))}
SELF_TEST_CONFIGS = ((4, 128, 4), (8, 64, 4))  # BLOCK_K = 64 always takes the generic path
SELF_TEST_BATCHES = (1, 2, 3, 8, 16)


# ----------------------------------------------------------------------------------------------- kernel

@triton.jit
def _rows_kernel(x_ptr, y_ptr, w_ptr, desc_ptr, sm_ptr, nib_ptr, high_ptr, tail_ptr, M, N, K, n_full,
                 PACKED: tl.constexpr, ALIGNED: tl.constexpr, EVEN_K: tl.constexpr,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)  # weight rows = output features
    row_ok = rows < N
    rows64 = rows.to(tl.int64)
    m = tl.arange(0, BLOCK_M)  # input rows (batch)
    m_ok = m < M
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        if EVEN_K:
            wmask = tl.broadcast_to(row_ok[:, None], (BLOCK_N, BLOCK_K))
            xmask = tl.broadcast_to(m_ok[:, None], (BLOCK_M, BLOCK_K))
        else:
            wmask = row_ok[:, None] & (cols < K)[None, :]
            xmask = m_ok[:, None] & (cols < K)[None, :]
        x = tl.load(x_ptr + m[:, None] * K + cols[None, :], mask=xmask, other=0.0)
        if PACKED:  # one decode of the weight tile, shared by all BLOCK_M input rows below
            if ALIGNED:
                bits = _aligned_words(desc_ptr, sm_ptr, nib_ptr, high_ptr, rows64, row_ok, k0, K, BLOCK_N, BLOCK_K)
            else:
                bits = _generic_words(desc_ptr, sm_ptr, nib_ptr, high_ptr, tail_ptr,
                                      rows64[:, None] * K + cols[None, :], wmask, n_full)
            w = _to_fp16(bits)
        else:
            w = tl.load(w_ptr + rows64[:, None] * K + cols[None, :], mask=wmask, other=0.0)
        acc += tl.sum(x.to(tl.float32)[:, None, :] * w.to(tl.float32)[None, :, :], axis=2)
    tl.store(y_ptr + m[:, None] * N + rows[None, :], acc.to(tl.float16), mask=m_ok[:, None] & row_ok[None, :])


def kernel_args(x, y, config, dev=None, dense=None, generic=False):
    """Positional arguments and constexprs of _rows_kernel, shared by the launcher and the offline compiler."""
    block_n, block_k, warps = config
    m, k = x.shape
    if dev is not None:
        n, k_w, n_full = dev["n"], dev["k"], dev["n_full"]
        streams = (dev["desc"], dev["sm"], dev["nib"], dev["high"], dev["tail"])
        aligned, w = is_aligned(dev, block_k) and not generic, x  # w_ptr is never read when PACKED
    else:
        (n, k_w), n_full, streams, aligned, w = dense.shape, 0, (x,) * 5, False, dense  # streams never read
    check(k_w == k and tuple(y.shape) == (m, n), f"shape mismatch x {tuple(x.shape)} y {tuple(y.shape)} w {n}x{k_w}")
    check(1 <= m <= MAX_ROWS, f"{m} input rows; this kernel handles 1..{MAX_ROWS}")
    args = (x, y, w, *streams, m, n, k, n_full)
    meta = dict(PACKED=dev is not None, ALIGNED=aligned, EVEN_K=k % block_k == 0,
                BLOCK_M=triton.next_power_of_2(m), BLOCK_N=block_n, BLOCK_K=block_k)
    return args, meta, warps, (triton.cdiv(n, block_n),)


def triton_rows(x, y, config, dev=None, dense=None, generic=False):
    """y[M, N] = x[M, K] @ W^T with W packed (dev) or dense FP16; x and y must be contiguous, y preallocated."""
    check(x.is_contiguous() and y.is_contiguous(), "x and y must be contiguous")
    args, meta, warps, grid = kernel_args(x, y, config, dev, dense, generic)
    _rows_kernel[grid](*args, **meta, num_warps=warps)
    return y


# ----------------------------------------------------------------------------------------------- numerics

def batch_reference(w16, x, rows=1024):
    """FP64 sums of the exact FP16 products and of their magnitudes, each shaped (M, N)."""
    n = w16.shape[0]
    xd = x.double().T
    ref = torch.empty((n, x.shape[0]), dtype=torch.float64, device=w16.device)
    mag = torch.empty_like(ref)
    for s in range(0, n, rows):
        wd = w16[s:s + rows].double()
        ref[s:s + rows], mag[s:s + rows] = wd @ xd, wd.abs() @ xd.abs()
    return ref.T.contiguous(), mag.T.contiguous()


def batch_inputs(m, k, seed):
    """Deterministic input rows: even rows standard normal, odd rows uniform positive (no cancellation)."""
    gen = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randn(k, generator=gen) if i % 2 == 0 else torch.rand(k, generator=gen)
                        for i in range(m)]).half()


def versus(y, base):
    """Difference of two FP16 outputs of the same shape (NaN matches NaN)."""
    both = torch.isfinite(y) & torch.isfinite(base)
    diff = (y.double() - base.double()).abs()[both]
    return dict(max_abs_diff=float(diff.max()) if diff.numel() else None,
                bitwise_equal_fraction=float(same_bits(y, base).float().mean()),
                max_fp16_ulp=int((ordered(y) - ordered(base)).abs()[both].max()) if both.any() else None,
                finiteness_mismatches=int((torch.isfinite(y) != torch.isfinite(base)).sum()))


def score(y, ref, mag, k, stock=None, single=None):
    """Error of y (M, N) against the FP64 reference; optionally its difference from stock and batch invariance."""
    row = error_stats(y.reshape(-1), ref.reshape(-1), mag.reshape(-1), k)
    row["within_fp32_accumulation_bound"] = within_bound(row)
    if stock is not None:
        row["vs_stock"] = versus(y, stock)
    if single is not None:  # row 0 of this batch against the same input computed alone (M = 1)
        row["row0_bitwise_equal_to_batch1"] = bool(same_bits(y[0], single[0]).all())
    return row


# ----------------------------------------------------------------------------------------------- rank-0 shards

def tensor_name(part, layer):
    return f"model.layers.{layer}.{MODULE[part]}.{part}.weight"


def build_fused(get, fused, layer, full=FULL, tp=TP, rank=RANK):
    """Contiguous BF16 per-rank weight of `fused`, built from tensors of one layer only."""
    pieces, provenance = [], []
    for part, dim in FUSED[fused]:
        name = tensor_name(part, layer)
        t = get(name)
        check(t.dtype == torch.bfloat16 and tuple(t.shape) == full[part],
              f"{name}: expected BF16 {full[part]}, got {t.dtype} {tuple(t.shape)}")
        check(t.shape[dim] % tp == 0, f"{name}: dim {dim} not divisible by TP={tp}")
        size = t.shape[dim] // tp
        pieces.append(t.narrow(dim, rank * size, size))
        provenance.append(dict(tensor=name, dim=dim, start=rank * size, stop=(rank + 1) * size))
    w = torch.cat(pieces, 0).contiguous() if len(pieces) > 1 else pieces[0].contiguous()
    return w, provenance


# ----------------------------------------------------------------------------------------------- self-test

def check_rank_slicing():
    """Fused rows and columns come from the right tensors, ranks and order (scaled-down shapes, CPU)."""
    small = {p: (r // 64, c // 64) for p, (r, c) in FULL.items()}
    gen = torch.Generator().manual_seed(7)
    store = {tensor_name(p, 3): torch.randn(s, generator=gen).bfloat16() for p, s in small.items()}
    store.update({tensor_name(p, 4): torch.zeros(s, dtype=torch.bfloat16) for p, s in small.items()})  # decoy layer
    for rank in range(TP):
        w, _ = build_fused(store.__getitem__, "qkv_proj", 3, small, rank=rank)
        q, k, v = (store[tensor_name(p, 3)] for p in ("q_proj", "k_proj", "v_proj"))
        hq, hk = q.shape[0] // TP, k.shape[0] // TP
        check(torch.equal(w, torch.cat([q[rank * hq:(rank + 1) * hq], k[rank * hk:(rank + 1) * hk],
                                        v[rank * hk:(rank + 1) * hk]])), "qkv slicing")
        w, _ = build_fused(store.__getitem__, "gate_up_proj", 3, small, rank=rank)
        g, u = store[tensor_name("gate_proj", 3)], store[tensor_name("up_proj", 3)]
        h = g.shape[0] // TP
        check(torch.equal(w, torch.cat([g[rank * h:(rank + 1) * h], u[rank * h:(rank + 1) * h]])), "gate/up slicing")
        w, prov = build_fused(store.__getitem__, "down_proj", 3, small, rank=rank)
        d = store[tensor_name("down_proj", 3)]
        h = d.shape[1] // TP
        check(w.is_contiguous() and torch.equal(w, d[:, rank * h:(rank + 1) * h]), "down slicing")
        check(prov[0]["dim"] == 1 and prov[0]["start"] == rank * h, "down provenance")
    return "pass"


def self_test(args):
    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    device = "cpu" if interpret else ("cuda" if torch.cuda.is_available() else None)
    summary = dict(triton=triton.__version__, torch=torch.__version__, triton_device=device,
                   triton_interpreter=interpret, rank_slicing=check_rank_slicing(), cases=[])
    for name, words, finite in self_test_cases():
        if not finite:
            continue  # the exotic-word cases are covered by bench_packed_linear.py self-test
        p = Packed(words)
        row = dict(name=name, shape=list(words.shape), overflow_blocks=p.overflow_blocks, tail_words=int(p.tail.size))
        if device is None:
            row["triton"] = "skipped: no CUDA device and --interpret not given"
            summary["cases"].append(row)
            continue
        dev = p.device(device)
        w16 = torch_fp16(words).to(device)
        n, k = words.shape
        xs = batch_inputs(MAX_ROWS, k, args.seed).to(device)
        ref, mag = batch_reference(w16, xs)
        checks, equal = 0, True
        for config in SELF_TEST_CONFIGS:
            for m in SELF_TEST_BATCHES:
                x = xs[:m]
                outs = {}
                for kind, kw in (("dense", dict(dense=w16)), ("packed", dict(dev=dev)),
                                 ("packed_generic", dict(dev=dev, generic=True))):
                    y = triton_rows(x, torch.empty((m, n), dtype=torch.float16, device=device), config, **kw)
                    stats = score(y, ref[:m], mag[:m], k)
                    check(stats["within_fp32_accumulation_bound"],
                          f"{name}: {kind} {config} M={m} exceeds the FP32 error bound: {stats}")
                    outs[kind] = y
                    checks += 1
                equal &= bool(same_bits(outs["packed"], outs["dense"]).all())
                equal &= bool(same_bits(outs["packed_generic"], outs["dense"]).all())
        row.update(triton="pass", kernel_checks=checks, packed_equals_dense_bitwise=equal)
        summary["cases"].append(row)
        print(f"{name}: {row['triton']}", file=sys.stderr, flush=True)
    check(any(c["overflow_blocks"] for c in summary["cases"]), "no overflow blocks exercised")
    check(any(c["tail_words"] for c in summary["cases"]), "no tail words exercised")
    print(json.dumps(summary, indent=2))
    return summary


# ----------------------------------------------------------------------------------------------- offline sm_75

class _Arg:
    """Tensor stand-in for offline compiles: dtype and shape only; 16-byte aligned like every torch allocation."""
    def __init__(self, dtype, shape=()):
        self.dtype, self.shape = dtype, shape


def compile_spec(m, config, packed, k=4096, n=4096, target=(75, 32)):
    """Cross-compile one specialization the way the runtime JIT would specialize it (ints == 1 -> constexpr,
    ints and pointers divisible by 16 -> divisibility hints). Every benchmark shape gives the same specialization:
    N, K and N*K are multiples of 16 and K is a multiple of BLOCK_K."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    x, y = _Arg(torch.float16, (m, k)), _Arg(torch.float16, (m, n))
    if packed:
        dev = dict(desc=_Arg(torch.int32), sm=_Arg(torch.uint8), nib=_Arg(torch.uint8), high=_Arg(torch.uint8),
                   tail=_Arg(torch.int16), n=n, k=k, n_full=n * k)
        args, meta, warps, _ = kernel_args(x, y, config, dev=dev)
    else:
        args, meta, warps, _ = kernel_args(x, y, config, dense=_Arg(torch.float16, (n, k)))
    names = _rows_kernel.arg_names
    signature, constexprs, attrs = {}, dict(meta), {}
    for i, (pname, value) in enumerate(zip(names, args)):
        if isinstance(value, int):
            if value == 1:
                signature[pname], constexprs[pname] = "constexpr", 1
                continue
            signature[pname] = "i32"
        else:
            signature[pname] = "*" + {torch.float16: "fp16", torch.int32: "i32", torch.uint8: "u8",
                                      torch.int16: "i16"}[value.dtype]
        if not isinstance(value, int) or value % 16 == 0:
            attrs[(i,)] = [["tt.divisibility", 16]]
    for pname in meta:
        signature[pname] = "constexpr"
    started = time.perf_counter()
    c = triton.compile(ASTSource(fn=_rows_kernel, signature=signature, constexprs=constexprs, attrs=attrs),
                       target=GPUTarget("cuda", *target), options=dict(num_warps=warps))
    seconds = time.perf_counter() - started
    ptx, cubin = c.asm["ptx"], c.asm["cubin"]
    return dict(M=m, config=list(config), packed=packed, meta=meta, compile_s=seconds,
                triton_shared=c.metadata.shared, cubin_bytes=len(cubin), cubin_sha256=hashlib.sha256(cubin).hexdigest(),
                ptx_fma=ptx.count("fma.rn"), ptx_mma=ptx.count("mma.sync"),
                ptx_local=ptx.count("ld.local") + ptx.count("st.local"), **resource_usage(cubin))


def resource_usage(cubin):
    """REG/STACK/SHARED/LOCAL from the cuobjdump bundled with Triton."""
    from triton import knobs

    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(cubin)
        f.flush()
        out = subprocess.run([knobs.nvidia.cuobjdump.path, "-res-usage", f.name], capture_output=True, text=True,
                             timeout=60, check=True).stdout
    usage = {}
    for token in out.replace(",", " ").split():
        key, sep, value = token.partition(":")
        if sep and key in ("REG", "STACK", "SHARED", "LOCAL") and value.isdigit():
            usage[key.lower()] = int(value)
    if not {"reg", "stack", "local"} <= usage.keys():
        raise RuntimeError(f"cuobjdump returned incomplete resource data: {usage}")
    return usage


def compile_sm75(args):
    if os.environ.get("TRITON_INTERPRET") == "1":
        raise RuntimeError("compile-sm75 needs the Triton compiler; drop --interpret")
    configs = {m: tuple(args.config) if args.config else CONFIGS[m] for m in BATCHES}
    rows = []
    for m in BATCHES:
        for config in configs[m]:
            for packed in (True, False):
                row = compile_spec(m, config, packed)
                rows.append(row)
                print(f"M={m:2d} {config} {'packed' if packed else 'dense '} regs {row.get('reg')} "
                      f"stack {row.get('stack')} local {row.get('local')} shared {row['triton_shared']} "
                      f"ptx_local {row['ptx_local']} ({row['compile_s']:.1f} s)", file=sys.stderr, flush=True)
    report = dict(triton=triton.__version__, target="cuda:75", warp_size=32, specializations=rows,
                  spill_free=all(r.get("local", 0) == 0 and r.get("stack", 0) == 0 and r["ptx_local"] == 0
                                 for r in rows))
    if args.out:
        if args.out.exists():
            raise FileExistsError(f"{args.out} exists; choose a new path")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(specializations=len(rows), spill_free=report["spill_free"],
                          max_regs=max(r.get("reg", 0) for r in rows))))
    return report


# ----------------------------------------------------------------------------------------------- GPU benchmark

def bench_shape(fused, w_bf16, provenance, xs, args, device="cuda"):
    """Pack one fused BF16 weight, check it on `device` and time every batch size (cpu: interpreter smoke test)."""
    words = w_bf16.view(torch.int16).numpy().view(np.uint16)
    n, k = words.shape
    started = time.perf_counter()
    p = Packed(words)  # also checks the probe's decode() against the source
    encode_s = time.perf_counter() - started
    record = dict(name=fused, shape=[n, k], slices=provenance, cpu_encode_s=encode_s,
                  format=dict(blocks=p.blocks, overflow_blocks=p.overflow_blocks, tail_words=int(p.tail.size)),
                  bytes=dict(fp16_dense=n * k * 2, packed_actual=p.nbytes, packed_to_fp16=p.nbytes / (n * k * 2)))
    dev = p.device(device)
    w16 = torch_fp16(words).to(device)
    check(w16.is_contiguous(), "dense FP16 copy must be contiguous")
    configs = {m: tuple(args.config) if args.config else CONFIGS[triton.next_power_of_2(m)] for m in args.batches}

    # Every word and FP16 value, decoded on the GPU with each timed tile shape.
    src = torch.from_numpy(words.view(np.int16)).to(device)
    exact = []
    for block_n, block_k in sorted({(c[0], c[1]) for cs in configs.values() for c in cs}):
        check(is_aligned(dev, block_k), f"{fused}: BLOCK_K={block_k} would take the generic path")
        check(torch.equal(triton_decode(dev, block_n, block_k, raw=True), src), f"{fused}: words differ")
        check(bool(same_bits(triton_decode(dev, block_n, block_k, raw=False), w16).all()), f"{fused}: FP16 differs")
        exact.append(dict(block_n=block_n, block_k=block_k, words_exact=True, fp16_equal_to_torch_cpu=True))
    torch_cuda = w_bf16.to(device).to(torch.float16)
    record["exactness"] = dict(triton_decode=exact, words_checked=int(words.size),
                               torch_cuda_conversion_equal_to_cpu=bool(same_bits(torch_cuda, w16).all()))
    del src, torch_cuda
    torch.cuda.empty_cache()

    xs = xs[:, :k].contiguous().to(device)
    ref, mag = batch_reference(w16, xs)
    record["batches"] = []
    for m in args.batches:
        x = xs[:m]
        stock = torch.nn.functional.linear(x, w16)
        outs = {"torch_fp16_dense_linear": stock}
        alone = {"torch_fp16_dense_linear": torch.nn.functional.linear(x[:1], w16)}  # row 0 computed with M = 1
        variants = {"torch_fp16_dense_linear": lambda x=x: torch.nn.functional.linear(x, w16)}
        for config in configs[m]:
            tag = "x".join(map(str, config))
            for kind, kw in (("triton_dense", dict(dense=w16)), ("triton_packed", dict(dev=dev))):
                y = torch.empty((m, n), dtype=torch.float16, device=device)
                vname = f"{kind}[{tag}]"
                outs[vname] = triton_rows(x, y, config, **kw).clone()
                alone[vname] = triton_rows(x[:1], torch.empty((1, n), dtype=torch.float16, device=device),
                                           config, **kw)
                variants[vname] = lambda x=x, y=y, config=config, kw=kw: triton_rows(x, y, config, **kw)
        checks = {}
        for vname, y in outs.items():
            row = score(y, ref[:m], mag[:m], k, stock=None if vname.startswith("torch") else stock,
                        single=alone[vname])
            if vname.startswith("triton"):  # FP32 accumulation of exact products: the bound holds for any order
                check(row["within_fp32_accumulation_bound"], f"{fused} M={m} {vname} exceeds the bound: {row}")
            checks[vname] = row
        for config in configs[m]:
            tag = "x".join(map(str, config))
            checks[f"triton_packed[{tag}]"]["vs_triton_dense_same_config"] = versus(
                outs[f"triton_packed[{tag}]"], outs[f"triton_dense[{tag}]"])
        smi_before = nvidia_smi()
        timing = timed(variants, args.warmup, args.inner, args.repeats)
        smi_after = nvidia_smi()
        moved = dict(torch_fp16_dense_linear=n * k * 2, triton_dense=n * k * 2, triton_packed=p.nbytes)
        best = {}
        for vname, row in timing.items():
            kind = vname.split("[")[0]
            row["weight_bytes"] = moved[kind]
            row["weight_gb_per_s_at_median"] = moved[kind] / (row["median_us"] * 1e-6) / 1e9
            if kind not in best or row["median_us"] < timing[best[kind]]["median_us"]:
                best[kind] = vname
        med = {kind: timing[v]["median_us"] for kind, v in best.items()}
        record["batches"].append(dict(
            rows=m, configs=[list(c) for c in configs[m]], checks=checks, timing=timing, best=best,
            stock_over_packed_best=med["torch_fp16_dense_linear"] / med["triton_packed"],
            triton_dense_best_over_packed_best=med["triton_dense"] / med["triton_packed"],
            packed_best_us_per_row=med["triton_packed"] / m, nvidia_smi_before=smi_before, nvidia_smi_after=smi_after))
        print(f"  {fused} M={m:2d}  stock {med['torch_fp16_dense_linear']:8.1f} us  triton dense "
              f"{med['triton_dense']:8.1f} us  packed {med['triton_packed']:8.1f} us ({best['triton_packed']})",
              file=sys.stderr, flush=True)
    del dev, w16, xs, ref, mag
    torch.cuda.empty_cache()
    return record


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
    check(all(1 <= m <= MAX_ROWS for m in args.batches), f"batches must lie in 1..{MAX_ROWS}")
    names = sorted({tensor_name(part, args.layer) for f in args.shapes for part, _ in FUSED[f]})
    folder, source = locate(names, args.model_dir)
    index = json.loads((folder / INDEX).read_text())["weight_map"]

    def get(name):
        with safe_open(folder / index[name], framework="pt", device="cpu") as handle:
            return handle.get_tensor(name)

    props = torch.cuda.get_device_properties(0)
    xs = batch_inputs(MAX_ROWS, max(EXPECTED[f][1] for f in args.shapes), args.seed)  # shapes use the first K
    report = dict(
        kind="small-batch GEMM diagnostic of exact packed BF16 weights vs dense FP16; not a serving measurement",
        scope=["one TP=2 rank-0 projection of one layer at a time; no engine, no communication, no attention",
               "latency per launch includes launch overhead averaged over back-to-back launches",
               "GPU clocks are not pinned; see nvidia_smi samples around each timed region",
               "every kernel uses the same FP16 rounding of the BF16 weights"],
        environment=dict(gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                         sm_count=props.multi_processor_count, total_memory=props.total_memory,
                         torch=torch.__version__, cuda=torch.version.cuda, cublas_fp16_reduced_precision_reduction=
                         torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
                         triton=triton.__version__, numpy=np.__version__, python=platform.python_version(),
                         nvidia_smi=nvidia_smi()),
        source=source,
        settings=dict(layer=args.layer, tp=TP, rank=RANK, shapes=args.shapes, batches=args.batches, seed=args.seed,
                      warmup=args.warmup, inner=args.inner, repeats=args.repeats,
                      configs={m: [list(c) for c in (args.config or CONFIGS[triton.next_power_of_2(m)])]
                               for m in args.batches},
                      inputs="row i: N(0,1) if i even else U(0,1), FP16; batch M uses rows 0..M-1",
                      conversion="BF16 bits << 16 bitcast to FP32, round-to-nearest-even to FP16",
                      kernel="one decoded BLOCK_N x BLOCK_K weight tile per K step, reused for all M rows; "
                             "FP32 accumulation, FP16 output",
                      reference="FP64 sum of exact FP16 products (cuBLAS DGEMM)",
                      timing="CUDA events, round-robin across variants per shape and batch, warm"),
        shapes=[])
    started = time.perf_counter()
    for fused in args.shapes:
        print(f"benchmarking {fused}", file=sys.stderr, flush=True)
        w, provenance = build_fused(get, fused, args.layer)
        check(tuple(w.shape) == EXPECTED[fused], f"{fused}: built {tuple(w.shape)}, expected {EXPECTED[fused]}")
        report["shapes"].append(bench_shape(fused, w, provenance, xs, args))
        del w
    report["wall_s"] = time.perf_counter() - started
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out} in {report['wall_s']:.0f} s", file=sys.stderr)
    return report


def parse_config(text):
    block_n, block_k, warps = (int(v) for v in text.split(","))
    check(all(v > 0 and v & (v - 1) == 0 for v in (block_n, block_k)), "BLOCK_N and BLOCK_K must be powers of two")
    return block_n, block_k, warps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    test = sub.add_parser("self-test", help="small-shape checks; Triton kernels with --interpret or a GPU")
    test.add_argument("--interpret", action="store_true", help="run the Triton kernel in the Triton CPU interpreter")
    test.add_argument("--seed", type=int, default=0)
    comp = sub.add_parser("compile-sm75", help="offline sm_75 cross-compile of the benchmark specializations")
    comp.add_argument("--out", type=Path, help="optional new JSON report path")
    comp.add_argument("--config", type=parse_config, action="append", help="BLOCK_N,BLOCK_K,num_warps for every M")
    run = sub.add_parser("bench", help="GPU diagnostic on TP=2 rank-0 shards of one pinned Qwen3-8B layer")
    run.add_argument("--out", type=Path, required=True, help="new JSON report path")
    run.add_argument("--model-dir", help="local checkpoint folder; hashes are recorded, not required")
    run.add_argument("--layer", type=int, default=18)
    run.add_argument("--shapes", nargs="+", choices=list(FUSED), default=list(FUSED))
    run.add_argument("--batches", nargs="+", type=int, default=list(BATCHES))
    run.add_argument("--config", type=parse_config, action="append", help="BLOCK_N,BLOCK_K,num_warps for every M")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--warmup", type=int, default=20)
    run.add_argument("--inner", type=int, default=10)
    run.add_argument("--repeats", type=int, default=40)
    args = parser.parse_args()
    {"self-test": self_test, "compile-sm75": compile_sm75, "bench": bench}[args.command](args)
