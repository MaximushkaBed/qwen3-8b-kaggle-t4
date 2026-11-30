import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins" / "draft_embeddings"))
from qwen_draft_embeddings.storage import lookup, pack_table


def test_packed_embedding_matches_rowwise_reference():
    rng = torch.Generator().manual_seed(540)
    dense = torch.randn(261, 12, generator=rng).half()
    dense[0] = 0
    ids = torch.tensor([[260, 7, 0], [1, 7, 255]])
    for bits in (4, 8):
        codes, scales = pack_table(dense, bits)
        limit = 2 ** (bits - 1) - 1
        values = dense[ids].float()
        scale = (values.abs().amax(-1, keepdim=True) / limit).half().float()
        ref = ((values / torch.where(scale > 0, scale, 1.)).round().clamp(-limit, limit) * scale).half()
        assert torch.equal(lookup(ids, codes, scales), ref)
        assert codes.nbytes + scales.nbytes == dense.numel() * bits // 8 + len(dense) * 2
