"""Paged GQA for a single short query, with partial attention merged in FP32."""
import torch
import triton
import triton.language as tl


@triton.jit
def _attend(Q, K, V, Out, Partial, LogZ, Offsets, Context, Table,
            qst: tl.constexpr, qsh: tl.constexpr, ost: tl.constexpr, osh: tl.constexpr,
            ksb: tl.constexpr, kst: tl.constexpr, ksh: tl.constexpr,
            vsb: tl.constexpr, vst: tl.constexpr, vsh: tl.constexpr,
            tst: tl.constexpr, page: tl.constexpr, kv_heads: tl.constexpr,
            scale: tl.constexpr, splits: tl.constexpr, tile: tl.constexpr, out_tile: tl.constexpr):
    seq, head_tile, part = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    head = head_tile // (128 // out_tile)
    tile_index = head_tile % (128 // out_tile)
    out_dim = tile_index * out_tile + tl.arange(0, out_tile)
    first = tl.load(Offsets + seq)
    length = tl.load(Offsets + seq + 1) - first
    ctx = tl.load(Context + seq)
    if length == 0:
        return
    # Four consecutive heads share the same K/V. Up to four query tokens fill
    # the 16 rows of a single tensor-core tile.
    row, dim = tl.arange(0, 16), tl.arange(0, 128)
    token = row // 4
    q_head = head * 4 + row % 4
    q = tl.load(Q + ((first + token) * qst + q_head * qsh)[:, None] + dim[None, :],
                token[:, None] < length, 0)
    m = tl.full((16,), -1.e30, tl.float32)
    denom = tl.full((16,), 0, tl.float32)
    acc = tl.full((16, out_tile), 0, tl.float32)
    tiles = tl.cdiv(ctx, tile)
    begin = tiles * part // splits
    end = tiles * (part + 1) // splits
    for block in range(begin, end):
        pos = block * tile + tl.arange(0, tile)
        ids = tl.load(Table + seq * tst + pos // page, pos < ctx, 0)
        ko = ids * ksb + (pos % page) * kst + head * ksh
        vo = ids * vsb + (pos % page) * vst + head * vsh
        k = tl.load(K + ko[:, None] + dim[None, :], pos[:, None] < ctx, 0)
        v = tl.load(V + vo[:, None] + out_dim[None, :], pos[:, None] < ctx, 0)
        logits = tl.dot(q, tl.trans(k)) * scale
        valid = (pos[None, :] < ctx) & (pos[None, :] <= (ctx - length + token)[:, None])
        logits = tl.where(valid, logits, -1.e30)
        next_m = tl.maximum(m, tl.max(logits, axis=1))
        old_weight = tl.exp2(m - next_m)
        p = tl.where(valid, tl.exp2(logits - next_m[:, None]), 0.)
        acc = acc * old_weight[:, None] + tl.dot(p.to(tl.float16), v)
        denom = denom * old_weight + tl.sum(p, axis=1)
        m = next_m
    norm = tl.where(denom > 0., denom, 1.)
    acc /= norm[:, None]
    if splits == 1:
        offsets = (first + token) * ost + q_head * osh
        tl.store(Out + offsets[:, None] + out_dim[None, :], acc, token[:, None] < length)
    else:
        index = ((seq * kv_heads + head) * splits + part) * 16 + row
        tl.store(Partial + index[:, None] * 128 + out_dim[None, :], acc)
        if tile_index == 0:
            tl.store(LogZ + index, tl.where(denom > 0., m + tl.log2(norm), -1.e30))


@triton.jit
def _merge(Partial, LogZ, Out, Offsets, ost: tl.constexpr, osh: tl.constexpr,
           heads: tl.constexpr, splits: tl.constexpr):
    seq, head, row = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    first = tl.load(Offsets + seq)
    if first + row // 4 >= tl.load(Offsets + seq + 1):
        return
    part, dim = tl.arange(0, splits), tl.arange(0, 128)
    index = ((seq * heads + head) * splits + part) * 16 + row
    z = tl.load(LogZ + index)
    w = tl.exp2(z - tl.max(z, axis=0))
    a = tl.load(Partial + index[:, None] * 128 + dim[None, :])
    result = tl.sum(a * w[:, None], axis=0) / tl.sum(w, axis=0)
    tl.store(Out + (first + row // 4) * ost + (head * 4 + row % 4) * osh + dim, result)


def scratch(device, seqs, heads, splits):
    shape = (seqs, heads, splits, 16)
    partial = torch.empty((*shape, 128) if splits > 1 else (1,), device=device, dtype=torch.float32)
    logz = torch.empty(shape if splits > 1 else (1,), device=device, dtype=torch.float32)
    return partial, logz


def launch(q, k, v, out, cu, ctx, table, scale, buffers, splits, tile, out_tile=128, warps=4):
    partial, logz = buffers
    if out_tile not in (32, 64, 128):
        raise ValueError("Output tile must divide the 128-wide attention head")
    compiled = _attend[(ctx.shape[0], k.shape[2] * (128 // out_tile), splits)](
        q, k, v, out, partial, logz, cu, ctx, table, *q.stride()[:2], *out.stride()[:2],
        *k.stride()[:3], *v.stride()[:3], table.stride(0), k.shape[1], k.shape[2],
        scale * 1.4426950408889634, splits, tile, out_tile, num_warps=warps, num_stages=1)
    if splits > 1:
        _merge[(ctx.shape[0], k.shape[2], 16)](partial, logz, out, cu, *out.stride()[:2],
                                              k.shape[2], splits, num_warps=2)
    return compiled


# Captured CUDA graphs retain these device addresses. Distinct streams have
# independent scratch so overlapping launches cannot overwrite partials.
_buffers = {}


def run_single(q, k, v, out, cu, ctx, table, scale):
    key = (q.device, torch.cuda.current_stream(q.device).cuda_stream)
    buffers = _buffers.get(key)
    if buffers is None:
        buffers = scratch(q.device, 1, 4, 8)
        _buffers[key] = buffers
    launch(q, k, v, out, cu, ctx, table, scale, buffers, 8, 64)
