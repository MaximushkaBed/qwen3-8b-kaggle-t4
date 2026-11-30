"""Standalone GPU diagnostic for the opt-in SM75 prefill tile (plugins/t4_prefill).

Runs on one GPU with the installed vLLM v0.34.0 (pinned source hash) and calls three
variants of upstream ``unified_attention`` with identical synthetic paged-KV inputs
shaped like one TP2 rank of Qwen3-8B (16 Q heads, 4 KV heads, head 128, fp16,
block 64):

  stock    the imported upstream function, untouched
  control  the patched copy with a pass-through hook (must be bit-identical to stock)
  tuned    the patched copy with the SM75 2D tile (64, 32, 4, 1)

Each case is checked against an fp32 PyTorch reference over the gathered paged KV
and timed with CUDA events (alternating stock/tuned per iteration).

    python scripts/bench_t4_prefill.py                       # all cases
    python scripts/bench_t4_prefill.py --cases q2048,mixed_2048_dec30 --iters 50
    python scripts/bench_t4_prefill.py --tile 64,64,4,1 --json /tmp/t4-prefill.json
    python scripts/bench_t4_prefill.py --sass                # count HMMA in cached cubins

Exit status 1 if any accuracy check, control bit-identity check, or hook fails.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plugins" / "t4_prefill"))

from qwen_t4_prefill import patch, policy  # noqa: E402

NUM_Q_HEADS, NUM_KV_HEADS, HEAD = 16, 4, 128  # Qwen3-8B per TP2 rank
CTX = 1452  # 3500-token document: earlier context when its 2048-token chunk runs


def _seqs(rng, n, qlen, lo, hi):
    return [(qlen, int(torch.randint(lo, hi, (1,), generator=rng))) for _ in range(n)]


def build_cases(rng):
    """name -> list of (query_len, context_len) per sequence."""
    return {
        "q64": [(64, CTX)],
        "q128": [(128, CTX)],
        "q512": [(512, CTX)],
        "q2048": [(2048, CTX)],
        "q2048_fresh": [(2048, 0)],
        "q4x512": [(512, c) for c in (0, 512, 1024, 2988)],
        "mixed_2048_dec30": [(2048, CTX)] + _seqs(rng, 30, 1, 300, 3800),
        "mixed_512_verify30": [(512, CTX)] + _seqs(rng, 30, 4, 300, 3800),
        "mixed_128_dec8": [(128, 200)] + _seqs(rng, 8, 1, 300, 3800),
        "decode32": _seqs(rng, 32, 1, 300, 3800),
        "verify8": _seqs(rng, 8, 4, 300, 3800),
        "verify32": _seqs(rng, 32, 4, 300, 3800),
        "chunk64_verify30": [(64, CTX)] + _seqs(rng, 30, 4, 300, 3800),
    }


class Inputs:
    def __init__(self, seqs, block_size, device, gen):
        self.seqs = seqs
        qlens = [q for q, _ in seqs]
        self.seq_lens = [q + c for q, c in seqs]
        blocks = [math.ceil(s / block_size) for s in self.seq_lens]
        num_blocks = sum(blocks) + 8
        # The clean T4 log reports physical LBNHC: tokens precede heads in
        # memory, and K/V share the content dimension of each token/head.
        raw = torch.randn(
            num_blocks, block_size, NUM_KV_HEADS, 2 * HEAD,
            device=device, dtype=torch.float16, generator=gen,
        )
        self.k, self.v = raw.split(HEAD, dim=-1)
        perm = torch.randperm(num_blocks, device="cpu", generator=torch.Generator().manual_seed(1))
        table = torch.zeros(len(seqs), max(blocks), dtype=torch.int32)
        pos = 0
        for i, n in enumerate(blocks):
            table[i, :n] = perm[pos : pos + n].to(torch.int32)
            pos += n
        self.block_table = table.to(device)
        total = sum(qlens)
        self.q = torch.randn(total, NUM_Q_HEADS, HEAD, device=device, dtype=torch.float16, generator=gen)
        cu = [0]
        for q in qlens:
            cu.append(cu[-1] + q)
        self.cu = torch.tensor(cu, dtype=torch.int32, device=device)
        self.seqused_k = torch.tensor(self.seq_lens, dtype=torch.int32, device=device)
        self.max_q, self.max_k = max(qlens), max(self.seq_lens)
        one = torch.ones((), dtype=torch.float32, device=device)
        self.k_descale = one.expand(len(seqs), NUM_KV_HEADS)
        self.v_descale = one.expand(len(seqs), NUM_KV_HEADS)
        # Split-K scratch as TritonAttentionMetadataBuilder sizes it without decode
        # CUDA graphs and EAGLE3 depth 3: threshold 128 // KV heads, 16 segments,
        # rows = threshold x (1 + 3).
        self.seq_threshold_3D = 128 // NUM_KV_HEADS
        self.segments = 16
        rows = self.seq_threshold_3D * 4
        self.segm_out = torch.empty(rows, NUM_Q_HEADS, self.segments, HEAD, dtype=torch.float32, device=device)
        self.segm_max = torch.empty(rows, NUM_Q_HEADS, self.segments, dtype=torch.float32, device=device)
        self.segm_sum = torch.empty_like(self.segm_max)
        self.scale = HEAD**-0.5
        self.block_size = block_size

    def call(self, fn, out):
        fn(
            q=self.q, k=self.k, v=self.v, out=out,
            cu_seqlens_q=self.cu, max_seqlen_q=self.max_q,
            seqused_k=self.seqused_k, max_seqlen_k=self.max_k,
            softmax_scale=self.scale, causal=True, window_size=(-1, -1),
            block_table=self.block_table, softcap=0,
            q_descale=None, k_descale=self.k_descale, v_descale=self.v_descale,
            seq_threshold_3D=self.seq_threshold_3D,
            num_par_softmax_segments=self.segments,
            softmax_segm_output=self.segm_out,
            softmax_segm_max=self.segm_max,
            softmax_segm_expsum=self.segm_sum,
        )

    def reference(self):
        out = torch.empty(self.q.shape, dtype=torch.float32, device=self.q.device)
        group = NUM_Q_HEADS // NUM_KV_HEADS
        for i, ((qlen, ctx), slen) in enumerate(zip(self.seqs, self.seq_lens)):
            nb = math.ceil(slen / self.block_size)
            ids = self.block_table[i, :nb].long()
            k = self.k[ids].reshape(-1, NUM_KV_HEADS, HEAD)[:slen].float()
            v = self.v[ids].reshape(-1, NUM_KV_HEADS, HEAD)[:slen].float()
            k = k.repeat_interleave(group, dim=1)
            v = v.repeat_interleave(group, dim=1)
            q = self.q[self.cu[i] : self.cu[i + 1]].float()
            s = torch.einsum("lhd,shd->hls", q, k) * self.scale
            qpos = torch.arange(qlen, device=q.device)[:, None] + ctx
            kpos = torch.arange(slen, device=q.device)[None, :]
            s.masked_fill_(kpos > qpos, float("-inf"))
            out[self.cu[i] : self.cu[i + 1]] = torch.einsum("hls,shd->lhd", s.softmax(-1), v)
            del s
        return out

    def flops(self):
        # causal QK^T + PV: 4 * head * Q heads per visible (query, key) pair
        pairs = sum(q * c + q * (q + 1) // 2 for q, c in self.seqs)
        return 4 * HEAD * NUM_Q_HEADS * pairs


def first_call_ms(fn, inp, out):
    """Wall time of one call; includes Triton JIT when the constexpr key is new."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    inp.call(fn, out)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3


def timed(fns, inp, outs, warmup, iters):
    times = {name: [] for name in fns}
    for name, fn in fns.items():
        for _ in range(warmup):
            inp.call(fn, outs[name])
    torch.cuda.synchronize()
    names = list(fns)
    for it in range(iters):
        for name in names if it % 2 == 0 else names[::-1]:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            inp.call(fns[name], outs[name])
            b.record()
            b.synchronize()
            times[name].append(a.elapsed_time(b))
    return times


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def sass_report():
    exe = shutil.which("cuobjdump")
    cache = Path(os.environ.get("TRITON_CACHE_DIR", Path.home() / ".triton" / "cache"))
    if exe is None:
        return {"error": "cuobjdump not on PATH"}
    report = {}
    for cubin in cache.rglob("kernel_unified_attention*.cubin"):
        try:
            sass = subprocess.run([exe, "-sass", str(cubin)], capture_output=True, text=True, timeout=60).stdout
        except Exception as e:  # noqa: BLE001
            report[str(cubin)] = str(e)
            continue
        meta = cubin.with_suffix(".json")
        consts = {}
        if meta.exists():
            m = json.loads(meta.read_text())
            consts = {k: m.get(k) for k in ("num_warps", "num_stages")}
        report[str(cubin)] = {"HMMA": sass.count("HMMA"), "LDSM": sass.count("LDSM"), **consts}
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default="all")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--tile", default=",".join(map(str, policy.TUNED_2D)),
                    help="BLOCK_M,TILE_SIZE,num_warps,num_stages for the tuned variant")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json")
    ap.add_argument("--sass", action="store_true")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "needs a CUDA GPU"
    dev = torch.device("cuda", torch.cuda.current_device())
    cap = torch.cuda.get_device_capability(dev)
    import triton
    import vllm

    mod = __import__(patch.MODULE, fromlist=["unified_attention"])
    stock = patch._original(mod)  # unwraps if the plugin is already installed
    tile = tuple(int(x) for x in args.tile.split(","))
    control = patch.build_variant(None, "control", mod)
    tuned = patch.build_variant(tile, "bench", mod)
    print(f"# {torch.cuda.get_device_name(dev)} sm_{cap[0]}{cap[1]} torch {torch.__version__} "
          f"triton {triton.__version__} vllm {vllm.__version__}")
    print(f"# pinned {patch.PINNED_SHA256[:12]} ok; hook at {mod.__file__}:{tuned._qwen_t4_prefill_line}; "
          f"tuned tile {tile}; batch_invariant={mod.is_batch_invariant}")
    if cap != (7, 5):
        print("# WARNING: not SM75 - the tuned variant falls back to stock everywhere")

    rng = torch.Generator().manual_seed(args.seed)
    cases = build_cases(rng)
    if args.cases != "all":
        cases = {k: cases[k] for k in args.cases.split(",")}

    hdr = (f"{'case':20} {'tok':>5} {'path':>16} {'stock ms':>9} {'tuned ms':>9} {'x':>5} "
           f"{'p10-p90 stock':>14} {'p10-p90 tuned':>14} {'TF/s s/t':>10} {'err s':>8} {'err t':>8} "
           f"{'|s-t|':>8} {'jit ms':>7} ok")
    print(hdr)
    results, failed = [], False
    for name, seqs in cases.items():
        gen = torch.Generator(device=dev).manual_seed(args.seed + 17)
        inp = Inputs(seqs, args.block_size, dev, gen)
        outs = {n: torch.empty_like(inp.q) for n in ("stock", "control", "tuned")}
        ref = inp.reference()
        first = {"stock": first_call_ms(stock, inp, outs["stock"])}
        before = policy.COUNTS.copy()
        first["tuned"] = first_call_ms(tuned, inp, outs["tuned"])
        decision = policy.COUNTS - before
        path = next(iter(decision), "?")
        inp.call(control, outs["control"])
        torch.cuda.synchronize()
        err_s = (outs["stock"].float() - ref).abs().max().item()
        err_t = (outs["tuned"].float() - ref).abs().max().item()
        diff = (outs["stock"].float() - outs["tuned"].float()).abs().max().item()
        control_ok = torch.equal(outs["stock"], outs["control"])
        fallback_ok = path == "tuned" or torch.equal(outs["stock"], outs["tuned"])
        acc_ok = math.isfinite(err_t) and err_t <= 2 * err_s + 1e-3
        ok = control_ok and fallback_ok and acc_ok and path != "stock:hook_error"
        failed |= not ok
        times = timed({"stock": stock, "tuned": tuned}, inp, outs, args.warmup, args.iters)
        ms_s, ms_t = statistics.median(times["stock"]), statistics.median(times["tuned"])
        fl = inp.flops()
        row = dict(case=name, tokens=inp.q.shape[0], seqs=len(seqs), path=path,
                   stock_ms=ms_s, tuned_ms=ms_t, speedup=ms_s / ms_t,
                   stock_p10=pct(times["stock"], .1), stock_p90=pct(times["stock"], .9),
                   tuned_p10=pct(times["tuned"], .1), tuned_p90=pct(times["tuned"], .9),
                   stock_tflops=fl / ms_s / 1e9, tuned_tflops=fl / ms_t / 1e9,
                   err_stock=err_s, err_tuned=err_t, stock_vs_tuned=diff,
                   control_bit_identical=control_ok, fallback_bit_identical=fallback_ok,
                   first_call_ms=first, ok=ok)
        results.append(row)
        print(f"{name:20} {row['tokens']:5d} {path:>16} {ms_s:9.3f} {ms_t:9.3f} {row['speedup']:5.2f} "
              f"{row['stock_p10']:6.2f}-{row['stock_p90']:<7.2f} {row['tuned_p10']:6.2f}-{row['tuned_p90']:<7.2f} "
              f"{row['stock_tflops']:4.2f}/{row['tuned_tflops']:<5.2f} {err_s:8.1e} {err_t:8.1e} {diff:8.1e} "
              f"{first['tuned']:7.0f} {'ok' if ok else 'FAIL'}"
              + ("" if control_ok else " control!=stock") + ("" if fallback_ok else " fallback!=stock"))
        del inp, outs, ref
        torch.cuda.empty_cache()

    print("# decisions:", dict(policy.COUNTS))
    report = dict(device=torch.cuda.get_device_name(dev), capability=cap, tile=tile,
                  block_size=args.block_size, iters=args.iters, results=results)
    if args.sass:
        report["sass"] = sass_report()
        print("# sass:", json.dumps(report["sass"], indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
