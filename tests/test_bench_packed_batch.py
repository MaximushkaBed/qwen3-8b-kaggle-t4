"""CPU checks of scripts/bench_packed_batch.py: rank-0 slicing, the batch kernel in the Triton interpreter and one
per-shape benchmark record end to end (timing faked). The GPU run itself is `bench_packed_batch.py bench`."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

DEPS = all(importlib.util.find_spec(m) for m in ("numpy", "torch", "triton", "safetensors"))
if DEPS:
    import torch

    with patch.dict(os.environ, {"TRITON_INTERPRET": "1"}):
        import bench_packed_batch as bpb


def fake_timed(variants, warmup, inner, repeats):
    for fn in variants.values():
        fn()
    return {name: dict(median_us=10.0 + i, p10_us=9.0, p90_us=12.0, min_us=9.0, max_us=13.0, samples=repeats,
                       launches_per_sample=inner) for i, name in enumerate(variants)}


@unittest.skipUnless(DEPS, "needs numpy, torch, triton and safetensors")
class PackedBatchTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"TRITON_INTERPRET": "1"}))

    def test_rank0_slicing_takes_one_layer_in_vllm_order(self):
        self.assertEqual(bpb.check_rank_slicing(), "pass")
        self.assertEqual({f: tuple(s) for f, s in bpb.EXPECTED.items()},
                         {"gate_up_proj": (12288, 4096), "qkv_proj": (2048 + 512 + 512, 4096),
                          "down_proj": (4096, 6144)})

    def test_kernel_matches_reference_in_interpreter(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            summary = bpb.self_test(SimpleNamespace(seed=0))
        self.assertTrue(summary["triton_interpreter"])
        self.assertTrue(all(c["triton"] == "pass" and c["packed_equals_dense_bitwise"] for c in summary["cases"]))

    def test_bench_shape_record_on_cpu(self):
        gen = torch.Generator().manual_seed(3)
        w = (torch.randn(40, 256, generator=gen) * 0.02).bfloat16()  # N not a multiple of BLOCK_N
        w.view(-1)[::97] *= 300  # widen some blocks into overflow blocks
        args = SimpleNamespace(batches=[1, 3, 16], config=[(4, 128, 4)], warmup=0, inner=1, repeats=2)
        xs = bpb.batch_inputs(bpb.MAX_ROWS, 512, 0)
        with patch.object(bpb, "timed", fake_timed), patch.object(bpb, "nvidia_smi", lambda: {}), \
                contextlib.redirect_stderr(io.StringIO()):
            record = bpb.bench_shape("down_proj", w, [], xs, args, device="cpu")
        json.dumps(record)
        self.assertGreater(record["format"]["overflow_blocks"], 0)
        self.assertEqual([b["rows"] for b in record["batches"]], [1, 3, 16])
        for b in record["batches"]:
            packed = b["checks"]["triton_packed[4x128x4]"]
            self.assertTrue(packed["within_fp32_accumulation_bound"])
            self.assertEqual(packed["vs_triton_dense_same_config"]["bitwise_equal_fraction"], 1.0)
            self.assertIn("max_abs_diff", packed["vs_stock"])
            self.assertIn("row0_bitwise_equal_to_batch1", packed)
            self.assertEqual(set(b["best"]), {"torch_fp16_dense_linear", "triton_dense", "triton_packed"})


if __name__ == "__main__":
    unittest.main()
