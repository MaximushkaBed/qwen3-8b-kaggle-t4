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


def test_exact_draft_lookup_reconstructs_fp16_bits_on_regular_and_verbatim_blocks():
    from qwen_draft_embeddings.exact import lookup_exact, pack_exact

    rng = torch.Generator().manual_seed(1051)
    source = torch.randn(259, 128, generator=rng).bfloat16().half()
    draft = (source.float() * .875).bfloat16().half()
    draft[1, 66] = -32.
    draft[6, 3] = -0.
    draft[257, 0] = torch.finfo(torch.float16).tiny / 128
    source[258] = 0.
    draft[258] = 0.
    storage = pack_exact(source, draft)
    assert (storage[2] == 0).any() and (storage[2] > 0).any()
    ids = torch.arange(259)
    assert torch.equal(lookup_exact(ids, source, *storage).view(torch.int16), draft.view(torch.int16))
    ids = torch.tensor([[257, 6], [1, 1]])
    assert torch.equal(lookup_exact(ids, source, *storage).view(torch.int16), draft[ids].view(torch.int16))
