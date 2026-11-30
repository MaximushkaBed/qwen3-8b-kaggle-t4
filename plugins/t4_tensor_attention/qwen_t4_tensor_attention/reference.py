"""Independent FP32 reference for paged causal attention (test harness only).

Gathers each sequence's K/V through its block table, then computes dense
softmax attention in float32 with the chunked-prefill causal offset
``key_pos <= (seqused_k - q_len) + i``. Query rows are processed in slices so
long contexts do not need a full q_len x ctx score matrix per head at once.
Shares no code with the kernel or with vLLM.
"""

from __future__ import annotations

import torch


def paged_causal_reference(q, k_cache, v_cache, cu_seqlens_q, seqused_k, block_table,
                           softmax_scale, row_slice: int = 512):
    num_kv = k_cache.shape[2]
    group = q.shape[1] // num_kv
    block_size = k_cache.shape[1]
    cu = cu_seqlens_q.tolist()
    ctxs = seqused_k.tolist()
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    for s, ctx in enumerate(ctxs):
        q0, q1 = cu[s], cu[s + 1]
        q_len = q1 - q0
        if q_len == 0:
            continue
        nblk = -(-ctx // block_size)
        blocks = block_table[s, :nblk].long()
        kk = k_cache[blocks].reshape(-1, num_kv, k_cache.shape[3])[:ctx].float()
        vv = v_cache[blocks].reshape(-1, num_kv, v_cache.shape[3])[:ctx].float()
        kk = kk.repeat_interleave(group, dim=1)  # [ctx, Hq, D]
        vv = vv.repeat_interleave(group, dim=1)
        key_pos = torch.arange(ctx, device=q.device)
        prefix = ctx - q_len
        for r0 in range(0, q_len, row_slice):
            r1 = min(q_len, r0 + row_slice)
            qq = q[q0 + r0:q0 + r1].float()  # [rows, Hq, D]
            scores = torch.einsum("qhd,khd->hqk", qq, kk) * softmax_scale
            q_pos = prefix + torch.arange(r0, r1, device=q.device)
            masked = key_pos[None, :] > q_pos[:, None]
            scores.masked_fill_(masked[None], float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            out[q0 + r0:q0 + r1] = torch.einsum("hqk,khd->qhd", probs, vv)
    return out
