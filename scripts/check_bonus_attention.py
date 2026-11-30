"""Check the 30B model's eight query heads per KV head with paged, strided tensors."""
import argparse
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins/t4_tensor_attention"))
from qwen_t4_tensor_attention.dispatch import gqa8_views, paged_prefill
from qwen_t4_tensor_attention.reference import paged_causal_reference


@torch.inference_mode()
def check(device):
    torch.manual_seed(831)
    block = 16
    qlens = [1, 97, 251]
    ctx = torch.tensor([32, 142, 259], dtype=torch.int32, device=device)
    cu = torch.tensor([0, 1, 98, 349], dtype=torch.int32, device=device)
    ids = torch.randperm(60, dtype=torch.int32, device=device).view(3, 20)
    cache = torch.randn((60, 2, block, 2, 128), device=device, dtype=torch.float16)
    k, v = cache.unbind(1)
    q = torch.randn((sum(qlens), 17, 128), device=device, dtype=torch.float16)[:, :16]
    store = torch.full((sum(qlens), 17, 128), float("nan"), device=device, dtype=torch.float16)
    out = store[:, :16]
    args = (cu, ctx, ids, 1 / math.sqrt(128))
    expected = paged_causal_reference(q, k, v, *args)
    for qs, ks, vs, dest in gqa8_views(q, k, v, out):
        assert ks.stride(2) == vs.stride(2) == 0
        assert ks.untyped_storage().data_ptr() == k.untyped_storage().data_ptr()
        assert vs.untyped_storage().data_ptr() == v.untyped_storage().data_ptr()
        dest.copy_(paged_causal_reference(qs, ks, vs, *args))
    if device == "cpu":
        torch.testing.assert_close(out, expected.half(), rtol=0, atol=0)
    else:
        torch.testing.assert_close(out.float(), expected, atol=0.0015, rtol=0.001)
        out.fill_(float("nan"))
        paged_prefill(q, k, v, out, *args)
        torch.testing.assert_close(out.float(), expected, atol=0.005, rtol=0.005)
    assert torch.isnan(store[:, 16]).all()
    return {"device": device, "max_abs_vs_fp32": float((out.float()-expected).abs().max()),
            "rows": sum(qlens), "query_heads": q.shape[1], "kv_heads": k.shape[2]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.device)))
