import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compact_draft import mlp_rows, neuron_order, target_ids, vocabulary_rows


class CompactDraftTest(unittest.TestCase):
    def test_sparse_target_vocabulary_preserves_special_rows(self):
        ids = torch.tensor([1, 3, 6, 9, 11])
        mask = torch.zeros(12, dtype=torch.bool)
        mask[ids] = True
        self.assertTrue(torch.equal(target_ids({"d2t": ids - torch.arange(5), "t2d": mask}), ids))
        rows = vocabulary_rows(ids, 3, [9, 10, 11])
        self.assertEqual(ids[rows].tolist(), [1, 9, 11])
        self.assertEqual(vocabulary_rows(ids, 5, []).tolist(), list(range(5)))
        ranked = vocabulary_rows(ids, 3, [11], [6, 9, 3])
        self.assertEqual(ids[ranked].tolist(), [6, 9, 11])

    def test_neurons_share_the_same_gate_up_and_down_indices(self):
        prefix = "layers.0.mlp."
        data = torch.tensor([[2., 0.], [1., 0.], [4., 0.]])
        weights = {prefix + key + "_proj.weight": data.clone() for key in ("gate", "up")}
        weights[prefix + "down_proj.weight"] = data.T.contiguous()
        order = neuron_order(weights)
        self.assertEqual(order.tolist(), [2, 0, 1])
        compact = mlp_rows(weights, order[:2].sort().values)
        for name, value in compact.items():
            selected = data[[0, 2]]
            self.assertTrue(torch.equal(value, selected.T if "down_" in name else selected))
