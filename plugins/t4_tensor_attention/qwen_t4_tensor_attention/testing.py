"""Paged test-case construction shared by the CPU tests and the GPU benchmark.

K/V views are built exactly as vLLM v0.34.0 ``TritonAttentionImpl.forward``
builds them: a logical ``[num_blocks, num_kv_heads, block_size, 2 * head]``
cache, ``.transpose(1, 2)``, then ``.split(head, dim=-1)`` - so K and V are
non-contiguous, interleaved views. ``layout`` picks the physical order behind
the logical tensor (``hnd``: contiguous as logical; ``nhd``: tokens outer).

Poisoning makes over-reads visible instead of lucky: every cache slot, every
unused block-table entry (pointing at a NaN block) and every output element
starts as NaN, and q is a strided view into a wider qkv-like buffer.
"""

from __future__ import annotations

import math

import torch

HEAD = 128

# (q_len, seqused_k) per sequence; offset = seqused_k - q_len.
CASES = {
    # decodes, tiny and mid prefills, one full 2048 chunk, partial blocks
    "paged_mixed": [(1, 1500), (1, 37), (3, 900), (100, 100), (17, 400),
                    (2048, 2048), (1, 16), (250, 3000)],
    # chunked prefill with a large causal q-position offset, odd tails
    "chunk_offset": [(512, 4096), (511, 2047), (2048, 6144), (33, 150)],
    # one long document chunk at a deep offset
    "long_chunk": [(2048, 8192)],
    # one long prefill from scratch
    "long_prefill": [(4096, 4096)],
}
# Small shapes for the lane-level CPU model.
MODEL_CASE = [(1, 37), (5, 5), (40, 90), (33, 33), (17, 70), (2, 16)]


def make_paged_case(specs, num_kv_heads=8, queries_per_kv=4, block_size=16,
                    layout="hnd", device="cpu", seed=0, spare_blocks=7):
    gen = torch.Generator().manual_seed(seed)
    num_q_heads = num_kv_heads * queries_per_kv
    q_lens = [s[0] for s in specs]
    ctxs = [s[1] for s in specs]
    assert all(c >= q for q, c in specs)
    need = [math.ceil(c / block_size) for c in ctxs]
    num_blocks = sum(need) + spare_blocks + 1  # +1 poison block
    poison_block = num_blocks - 1

    shape = (num_blocks, num_kv_heads, block_size, 2 * HEAD)
    if layout == "hnd":
        logical = torch.full(shape, float("nan"), dtype=torch.float16)
    elif layout == "nhd":
        phys = torch.full((num_blocks, block_size, num_kv_heads, 2 * HEAD), float("nan"),
                          dtype=torch.float16)
        logical = phys.transpose(1, 2)
    else:
        raise ValueError(layout)
    logical = logical.to(device)

    # Non-contiguous, shuffled physical blocks; table rows are padded with the
    # poison block and have a row stride wider than their logical width.
    perm = torch.randperm(num_blocks - 1, generator=gen)[:sum(need)].tolist()
    width = max(need) + 3
    table_store = torch.full((len(specs), width + 5), poison_block, dtype=torch.int32)
    pos = 0
    for s, n in enumerate(need):
        table_store[s, :n] = torch.tensor(perm[pos:pos + n], dtype=torch.int32)
        pos += n
    block_table = table_store.to(device)[:, :width]

    kv = logical.transpose(1, 2)  # [blocks, block_size, kv_heads, 2*HEAD]
    key_cache, value_cache = kv.split(HEAD, dim=-1)
    for s, ctx in enumerate(ctxs):
        for j0 in range(0, ctx, block_size):
            n = min(block_size, ctx - j0)
            blk = int(table_store[s, j0 // block_size])
            vals = torch.randn((2, n, num_kv_heads, HEAD), generator=gen).to(torch.float16)
            key_cache[blk, :n] = vals[0].to(device)
            value_cache[blk, :n] = vals[1].to(device)

    total = sum(q_lens)
    row = (num_q_heads + 2 * num_kv_heads) * HEAD  # qkv-like token stride
    qkv = torch.randn((total, row), generator=gen).to(torch.float16).to(device)
    q = qkv[:, :num_q_heads * HEAD].view(total, num_q_heads, HEAD)
    out = torch.full((total, num_q_heads, HEAD), float("nan"), dtype=torch.float16,
                     device=device)
    cu = torch.zeros(len(specs) + 1, dtype=torch.int32)
    cu[1:] = torch.cumsum(torch.tensor(q_lens), 0)
    return dict(
        q=q, k=key_cache, v=value_cache, out=out,
        cu_seqlens_q=cu.to(device),
        seqused_k=torch.tensor(ctxs, dtype=torch.int32, device=device),
        block_table=block_table,
        max_seqlen_q=max(q_lens), max_seqlen_k=max(ctxs),
        softmax_scale=1.0 / math.sqrt(HEAD),
        specs=list(specs), layout=layout, block_size=block_size,
    )


def causal_flops(specs, num_q_heads, head=HEAD) -> float:
    """2 GEMMs x 2 flop/MAC over the visible (causal-offset) key range only."""
    pairs = 0
    for q_len, ctx in specs:
        prefix = ctx - q_len
        pairs += q_len * prefix + q_len * (q_len + 1) // 2
    return 4.0 * pairs * head * num_q_heads


def stock_kwargs(case, out=None):
    """Keyword set matching the v0.34.0 TRITON_ATTN call for FP16 KV."""
    import torch as _t

    descale = _t.ones((), dtype=_t.float32, device=case["q"].device).expand(
        case["seqused_k"].shape[0], case["k"].shape[2])
    try:
        from vllm.v1.kv_cache_interface import KVQuantMode

        mode = KVQuantMode.NONE
    except ImportError:
        mode = 0
    return dict(
        q=case["q"], k=case["k"], v=case["v"],
        out=case["out"] if out is None else out,
        cu_seqlens_q=case["cu_seqlens_q"], max_seqlen_q=case["max_seqlen_q"],
        seqused_k=case["seqused_k"], max_seqlen_k=case["max_seqlen_k"],
        softmax_scale=case["softmax_scale"], causal=True,
        alibi_slopes=None, use_alibi_sqrt=False, window_size=(-1, -1),
        block_table=case["block_table"], softcap=0, q_descale=None,
        k_descale=descale, v_descale=descale,
        seq_threshold_3D=None, num_par_softmax_segments=None,
        softmax_segm_output=None, softmax_segm_max=None, softmax_segm_expsum=None,
        sinks=None, output_scale=None, mm_prefix_range=None,
        rswa_prefix_lens=None, rswa_window=None, kv_quant_mode=mode,
        k_scale_cache=None, v_scale_cache=None, chunk_lookback=-1, use_td=False,
        mm_prefix_clamp_sliding_window=False,
    )
