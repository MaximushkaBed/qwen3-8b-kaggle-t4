"""Lane-level NumPy model of kernel.cu (CPU, no GPU needed).

Mirrors the kernel statement by statement: the q-block -> sequence search, the
paged tile loader with XOR swizzle, ``ldmatrix.x4`` (with and without
``.trans``) and ``mma.m16n8k8.row.col.f32.f16.f16.f32`` emulated from the PTX
ISA fragment tables, the causal-offset mask and the online softmax. It checks
index math and data flow; it cannot check PTX syntax, timing, or ex2.approx
rounding (np.exp2 is used), which only the GPU run can.
"""

from __future__ import annotations

import numpy as np

HEAD_DIM = 128
CHUNKS = HEAD_DIM // 8
QPK = 4
LOG2E = 1.4426950408889634
LANES = np.arange(32)
GID = LANES // 4
TIG = LANES % 4


def swz(row, chunk):
    return (row * CHUNKS + (chunk ^ (row & 7))) * 8


def ldsm_x4(smem, addrs, trans):
    """addrs: 32 element offsets (lane i -> row i%8 of matrix i//8)."""
    regs = np.empty((4, 32, 2), np.float16)
    for m in range(4):
        mat = np.stack([smem[addrs[8 * m + r]:addrs[8 * m + r] + 8] for r in range(8)])
        if trans:
            mat = mat.T
        regs[m, :, 0] = mat[GID, 2 * TIG]
        regs[m, :, 1] = mat[GID, 2 * TIG + 1]
    return regs


def mma1688(d, a, b):
    """d: [32,4] f32 accum, a: [32,2(reg),2(half)] f16, b: [32,2] f16."""
    A = np.zeros((16, 8), np.float32)
    A[GID, 2 * TIG], A[GID, 2 * TIG + 1] = a[:, 0, 0], a[:, 0, 1]
    A[GID + 8, 2 * TIG], A[GID + 8, 2 * TIG + 1] = a[:, 1, 0], a[:, 1, 1]
    B = np.zeros((8, 8), np.float32)
    B[2 * TIG, GID], B[2 * TIG + 1, GID] = b[:, 0], b[:, 1]
    C = np.zeros((16, 8), np.float32)
    C[GID, 2 * TIG], C[GID, 2 * TIG + 1] = d[:, 0], d[:, 1]
    C[GID + 8, 2 * TIG], C[GID + 8, 2 * TIG + 1] = d[:, 2], d[:, 3]
    D = A @ B + C
    return np.stack([D[GID, 2 * TIG], D[GID, 2 * TIG + 1],
                     D[GID + 8, 2 * TIG], D[GID + 8, 2 * TIG + 1]], axis=1)


def find_seq(cu, num_seqs, block_idx, block_q):
    lo, hi = 0, num_seqs
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if cu[mid] // block_q + mid <= block_idx:
            lo = mid
        else:
            hi = mid
    return lo


def run_model(q, k_cache, v_cache, cu, seqused, block_table, scale,
              token_groups=2, block_n=32):
    """q: [T,Hq,128] f16; caches: [blocks, bs, Hkv, 128] f16 (numpy)."""
    block_q = 16 * token_groups
    num_warps = QPK * token_groups
    threads = 32 * num_warps
    ntiles = block_n // 8
    num_seqs = len(seqused)
    num_kv = k_cache.shape[2]
    bs = k_cache.shape[1]
    out = np.full(q.shape, np.nan, np.float16)
    scale_log2 = np.float32(scale * LOG2E)
    neg_inf = np.float32(-np.inf)

    for bx in range(q.shape[0] // block_q + num_seqs):
        for kvh in range(num_kv):
            seq = find_seq(cu, num_seqs, bx, block_q)
            q_start = cu[seq]
            q_len = cu[seq + 1] - q_start
            t0 = (bx - (q_start // block_q + seq)) * block_q
            if t0 >= q_len:
                continue
            ctx = seqused[seq]
            prefix = ctx - q_len
            last_tok = min(t0 + block_q, q_len)
            kv_end = prefix + last_tok

            def load_tile(kv0):
                sk = np.zeros(block_n * HEAD_DIM, np.float16)
                sv = np.zeros(block_n * HEAD_DIM, np.float16)
                for tid in range(threads):
                    for i in range(block_n * CHUNKS // threads):
                        idx = tid + i * threads
                        row, chunk = idx // CHUNKS, idx % CHUNKS
                        key = kv0 + row
                        if key < ctx:
                            blk = block_table[seq, key // bs]
                            off = key % bs
                            o = swz(row, chunk)
                            sk[o:o + 8] = k_cache[blk, off, kvh, chunk * 8:chunk * 8 + 8]
                            sv[o:o + 8] = v_cache[blk, off, kvh, chunk * 8:chunk * 8 + 8]
                return sk, sv

            warps = []
            for w in range(num_warps):
                head = kvh * QPK + (w % QPK)
                tok0 = t0 + (w // QPK) * 16 + GID
                tok1 = tok0 + 8
                v0, v1 = tok0 < q_len, tok1 < q_len
                qa = np.zeros((CHUNKS, 32, 2, 2), np.float16)
                for k in range(CHUNKS):
                    for lane in range(32):
                        cols = slice(k * 8 + TIG[lane] * 2, k * 8 + TIG[lane] * 2 + 2)
                        if v0[lane]:
                            qa[k, lane, 0] = q[q_start + tok0[lane], head, cols]
                        if v1[lane]:
                            qa[k, lane, 1] = q[q_start + tok1[lane], head, cols]
                warps.append(dict(
                    head=head, tok0=tok0, tok1=tok1, v0=v0, v1=v1,
                    pos0=prefix + tok0, pos1=prefix + tok1, qa=qa,
                    min_pos=prefix + t0 + (w // QPK) * 16,
                    o=np.zeros((CHUNKS, 32, 4), np.float32),
                    m0=np.full(32, neg_inf), m1=np.full(32, neg_inf),
                    l0=np.zeros(32, np.float32), l1=np.zeros(32, np.float32)))

            for kv0 in range(0, kv_end, block_n):
                sk, sv = load_tile(kv0)
                for st in warps:
                    s = np.zeros((ntiles, 32, 4), np.float32)
                    for kk in range(0, CHUNKS, 4):
                        for n in range(ntiles):
                            addrs = swz(n * 8 + (LANES & 7), kk + (LANES >> 3))
                            b = ldsm_x4(sk, addrs, trans=False)
                            for i in range(4):
                                s[n] = mma1688(s[n], st["qa"][kk + i], b[i])
                    need_mask = (kv0 + block_n - 1 > st["min_pos"]) or (kv0 + block_n > ctx)
                    s *= scale_log2
                    if need_mask:
                        for n in range(ntiles):
                            for e in range(2):
                                key = kv0 + n * 8 + TIG * 2 + e
                                s[n, :, e] = np.where((key > st["pos0"]) | (key >= ctx),
                                                      neg_inf, s[n, :, e])
                                s[n, :, 2 + e] = np.where((key > st["pos1"]) | (key >= ctx),
                                                          neg_inf, s[n, :, 2 + e])
                    mx0 = np.maximum(st["m0"], s[:, :, 0:2].max(axis=(0, 2)))
                    mx1 = np.maximum(st["m1"], s[:, :, 2:4].max(axis=(0, 2)))
                    for x in (1, 2):  # __shfl_xor_sync within the quad
                        mx0 = np.maximum(mx0, mx0[LANES ^ x])
                        mx1 = np.maximum(mx1, mx1[LANES ^ x])
                    with np.errstate(invalid="ignore"):
                        al0 = np.exp2(st["m0"] - mx0)
                        al1 = np.exp2(st["m1"] - mx1)
                    st["m0"], st["m1"] = mx0, mx1
                    st["l0"] = st["l0"] * al0
                    st["l1"] = st["l1"] * al1
                    st["o"][:, :, 0:2] *= al0[None, :, None]
                    st["o"][:, :, 2:4] *= al1[None, :, None]
                    p = np.empty_like(s)
                    p[:, :, 0:2] = np.exp2(s[:, :, 0:2] - mx0[None, :, None])
                    p[:, :, 2:4] = np.exp2(s[:, :, 2:4] - mx1[None, :, None])
                    st["l0"] = st["l0"] + p[:, :, 0:2].sum(axis=(0, 2))
                    st["l1"] = st["l1"] + p[:, :, 2:4].sum(axis=(0, 2))
                    pa = np.empty((ntiles, 32, 2, 2), np.float16)
                    pa[:, :, 0, :] = p[:, :, 0:2]
                    pa[:, :, 1, :] = p[:, :, 2:4]
                    for n in range(ntiles):
                        for dc in range(0, CHUNKS, 4):
                            addrs = swz(n * 8 + (LANES & 7), dc + (LANES >> 3))
                            b = ldsm_x4(sv, addrs, trans=True)
                            for i in range(4):
                                st["o"][dc + i] = mma1688(st["o"][dc + i], pa[n], b[i])

            for st in warps:
                l0, l1 = st["l0"].copy(), st["l1"].copy()
                for x in (1, 2):
                    l0 = l0 + l0[LANES ^ x]
                    l1 = l1 + l1[LANES ^ x]
                for d in range(CHUNKS):
                    for lane in range(32):
                        cols = slice(d * 8 + TIG[lane] * 2, d * 8 + TIG[lane] * 2 + 2)
                        if st["v0"][lane]:
                            out[q_start + st["tok0"][lane], st["head"], cols] = (
                                st["o"][d, lane, 0:2] / l0[lane])
                        if st["v1"][lane]:
                            out[q_start + st["tok1"][lane], st["head"], cols] = (
                                st["o"][d, lane, 2:4] / l1[lane])
    return out
