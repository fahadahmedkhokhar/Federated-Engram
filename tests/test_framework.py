import unittest

import numpy as np
import torch

from federated_engram.config import MemoryConfig
from federated_engram.data import Record, partition
from federated_engram.model import Engram
from federated_engram.transport import UpdateGate, gaussian_epsilon


class FrameworkTests(unittest.TestCase):
    def test_ideal_privacy_budget_composes(self):
        self.assertGreater(gaussian_epsilon(2, 2, 1e-6), gaussian_epsilon(1, 2, 1e-6))
        with self.assertRaises(ValueError):
            gaussian_epsilon(1, 0, 1e-6)

    def test_participants_stay_in_one_partition(self):
        records = [
            Record(str(person), f"Visit {visit}", person % 2, 60 + person)
            for person in range(16) for visit in range(2)
        ]
        splits = partition(records, sites=4, seed=7)
        ids = [{row.participant_id for row in split} for split in splits.values()]
        self.assertEqual(sum(map(len, ids)), len(set.union(*ids)))
        self.assertEqual(sum(map(len, splits.values())), len(records))

    def test_merge_weights_only_across_active_rows(self):
        gate = UpdateGate(2.0, 10, 0.0, 0.05)
        shared = np.full((1, 3, 2), 0.5, dtype=np.float32)
        first = gate.pack(np.array([[[1, 0], [0, 1], [9, 9]]]), np.array([[1, 1, 0]], bool), 2)
        second = gate.pack(np.array([[[0, 1], [9, 9], [9, 9]]]), np.array([[1, 0, 0]], bool), 6)
        np.testing.assert_allclose(
            gate.merge(shared, first + second), [[[0.75, 1.25], [0.5, 1.5], [0.5, 0.5]]]
        )

    def test_payload_is_padded_and_clipped(self):
        gate = UpdateGate(1.0, 1, 0.0, 0.05)
        packed = gate.pack(np.array([[[3, 4], [10, 0]]]), np.array([[1, 0]], bool), 1)
        np.testing.assert_allclose(packed, [[[0.6, 0.8, 1.0], [0, 0, 0]]])
        noisy = UpdateGate(1.0, 1, 0.2, 0.05).pack(
            np.zeros((1, 2, 2)), np.zeros((1, 2), dtype=bool), 0
        )
        self.assertTrue(np.all(noisy != 0))

    def test_engram_residual_is_causal_and_trainable(self):
        module = Engram(MemoryConfig("test", "test", 0, 8, 4, 128), 16)
        hidden = torch.randn(1, 5, 16)
        ids = torch.randint(8, (1, 5, 4))
        result = module(hidden, ids)
        torch.testing.assert_close(result[:, :3], module(hidden[:, :3], ids[:, :3]))
        result.square().mean().backward()
        self.assertGreater(module.shared.grad.abs().sum().item(), 0)
        self.assertGreater(module.private.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
