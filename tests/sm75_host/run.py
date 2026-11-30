"""Run the CUDA kernel control flow on glibc host fibers with software warp instructions, then compare to dense FP32."""

from pathlib import Path
import hashlib, sys, subprocess, ctypes as C, json
import numpy as np

here = Path(__file__).resolve().parent
repo = here.parents[1]
from tempfile import TemporaryDirectory

work_dir = TemporaryDirectory()
build_dir = Path(work_dir.name)
plugin = repo / "plugins/t4_tensor_attention"
sys.path.insert(0, str(plugin))
from qwen_t4_tensor_attention.runtime import Params

src = (plugin / "qwen_t4_tensor_attention/kernel.cu").read_text()
base = src[: src.index("static __device__ __forceinline__ u32 smem_addr")]
body = src[src.index("static __device__ __forceinline__ int swz") :]
cpp = "\n".join(
    [
        (here / "simt.h").read_text(),
        base,
        (here / "primitives.h").read_text(),
        body,
        (here / "entry.h").read_text(),
    ]
)
(build_dir / "host.cpp").write_text(cpp)
res = []
for tg, bn in [(2, 32), (1, 32), (1, 64)]:
    lib = build_dir / f"host{tg}_{bn}.so"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-fPIC",
            "-shared",
            f"-DTOKEN_GROUPS={tg}",
            f"-DBLOCK_N={bn}",
            build_dir / "host.cpp",
            "-o",
            lib,
        ],
        check=True,
    )
    run = C.CDLL(str(lib)).host_run
    run.argtypes = [Params, C.c_int]
    for seed, (qs, ctx) in enumerate(
        [([1, 17, 33], [8, 17, 49]), ([35, 0, 4], [145, 7, 37])]
    ):
        rng = np.random.default_rng(seed)
        D, H, bs = 128, 2, 16
        lengths = np.array(ctx, dtype=np.int32)
        cu = np.array([0, *np.cumsum(qs)], dtype=np.int32)
        blocks = np.ceil(lengths / bs).astype(int)
        bt = np.full((len(qs), blocks.max() + 3), -1, dtype=np.int32)
        perm = rng.permutation(blocks.sum() + 2)
        for i, n in enumerate(blocks):
            bt[i, :n] = perm[blocks[:i].sum() : blocks[:i].sum() + n]

        def rnd(shape):
            return rng.normal(size=shape).astype(np.float16)

        q = rnd((cu[-1] + 1, 4 * H + 1, D))[:-1, :-1]
        raw = rnd((len(perm), bs, H, 2 * D))
        k, v = raw[..., :D], raw[..., D:]
        output = np.full((cu[-1] + 1, 4 * H + 1, D), np.nan, dtype=np.float16)
        o = output[:-1, :-1]
        scale = D**-0.5

        def strides(t):
            return [v // 2 for v in t.strides[:-1]]

        p = Params(
            *[t.ctypes.data for t in (q, k, v, o, cu, lengths, bt)],
            *strides(q),
            *strides(o),
            *strides(k),
            *strides(v),
            bt.strides[0] // 4,
            len(qs),
            bs,
            q.shape[1],
            H,
            scale * np.log2(np.e),
            0,
        )
        run(p, int(cu[-1]))
        reference = np.empty(o.shape, dtype=np.float32)
        for i, qlen in enumerate(qs):
            if not qlen:
                continue
            kk, vv = [
                np.repeat(
                    t[bt[i, : blocks[i]]].reshape(-1, H, D)[: ctx[i]], 4, axis=1
                ).astype("f")
                for t in (k, v)
            ]
            Q = q[cu[i] : cu[i + 1]].astype("f")
            logits = np.einsum("qhd,khd->qhk", Q, kk) * scale
            m = np.arange(ctx[i])[None, :] > np.arange(qlen)[:, None] + ctx[i] - qlen
            logits = np.where(m[:, None, :], -np.inf, logits)
            ps = np.exp(logits - logits.max(-1, keepdims=True))
            ps /= ps.sum(-1, keepdims=True)
            reference[cu[i] : cu[i + 1]] = np.einsum("qhk,khd->qhd", ps, vv)
        err = np.abs(reference - o)
        mx = float(err.max())
        rms = float(np.mean(err**2) ** 0.5)
        assert (
            np.isfinite(o).all()
            and np.isnan(output[-1]).all()
            and np.isnan(output[:, -1]).all()
            and mx < 0.004
        ), (mx, rms)
        res.append(
            dict(
                token_groups=tg,
                block_n=bn,
                q_lens=qs,
                seq_lens=ctx,
                output_elements=int(o.size),
                max_abs_error=mx,
                rms_error=rms,
            )
        )

result = dict(
    source_sha256=hashlib.sha256(src.encode()).hexdigest(),
    method="Actual paged kernel control flow compiled as host C++ with cooperative per-thread contexts and software implementations of SM75 warp instructions; FP32 dense NumPy reference. This does not test device code, driver behavior, or speed.",
    cases=res,
)
print(json.dumps(result, indent=2))
