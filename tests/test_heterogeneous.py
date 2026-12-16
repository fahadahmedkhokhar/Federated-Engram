import unittest

import numpy as np

from federated_engram.config import MODEL_PROFILES, site_config
from federated_engram.model import SPECIAL, complete_words, hash_words
from federated_engram.transport import ServerOptimizer, UpdateGate

RUN = {"model-id": "Qwen/Qwen3-0.6B", "revision": "r", "layer": 20, "rows": 64, "width": 8,
       "max-length": 384}


class AddressingTests(unittest.TestCase):
    def test_word_states_do_not_depend_on_token_boundaries(self):
        # Two tokenizers split the same text differently and use different special tokens.
        first = complete_words([SPECIAL, "MMSE", " score", " is", " 27", ".", SPECIAL])
        second = complete_words([SPECIAL, "MM", "SE", " sc", "ore is ", "2", "7.", SPECIAL])
        self.assertEqual(first[-1], second[-1])
        self.assertEqual(first[-1], ("is", "27", "."))
        # A coarser token can span a word boundary and skip a state, but never invents one.
        self.assertLessEqual(set(second), set(first))

    def test_words_are_normalized_and_partial_bytes_skipped(self):
        self.assertEqual(complete_words(["Ｈｉｐｐｏ", "campal� ", "Volume "])[-1],
                         ("hippocampal", "volume"))
        self.assertEqual(hash_words(("a", "b"), 64), hash_words(("a", "b"), 64))
        self.assertNotEqual(hash_words(("a", "b"), 2**20), hash_words(("ab", "c"), 2**20))
        bigram, trigram = hash_words(("a", "b"), 2**20), hash_words(("x", "a", "b"), 2**20)
        self.assertNotEqual(bigram, trigram)


class AggregationTests(unittest.TestCase):
    def contribution(self, gate, delta, active, examples):
        return gate.pack(np.asarray(delta, dtype=float), np.asarray(active, bool), examples)

    def test_fedavg_matches_existing_merge(self):
        gate = UpdateGate(2.0, 10, 0.0, 0.05)
        table = np.zeros((1, 2, 2), dtype=np.float32)
        update = self.contribution(gate, [[[1, 0], [0, 0]]], [[1, 0]], 5)
        optimizer = ServerOptimizer(gate, "fedavg", table.shape)
        np.testing.assert_allclose(optimizer.merge(table, update), gate.merge(table, update))

    def test_adaptive_methods_move_only_updated_rows_by_about_the_server_rate(self):
        gate = UpdateGate(2.0, 10, 0.0, 0.05)
        table = np.zeros((1, 2, 2), dtype=np.float32)
        update = self.contribution(gate, [[[0.5, -0.5], [0, 0]]], [[1, 0]], 5)
        for method in ("fedadam", "fedyogi"):
            optimizer = ServerOptimizer(gate, method, table.shape, lr=0.01, beta2=0.99, tau=1e-3)
            merged = optimizer.merge(table, update)
            self.assertTrue(np.all(merged[0, 1] == 0))
            self.assertTrue(np.all(np.sign(merged[0, 0]) == [1, -1]))
            self.assertTrue(np.all(np.abs(merged[0, 0]) < 0.011))
            again = optimizer.merge(merged, update)
            self.assertTrue(np.all(np.abs(again[0, 0]) > np.abs(merged[0, 0])))
        with self.assertRaises(ValueError):
            ServerOptimizer(gate, "median", table.shape)


class ProfileTests(unittest.TestCase):
    def test_sites_get_profile_backbones_and_shared_table_shape(self):
        self.assertEqual(site_config(RUN, 1).model_id, "Qwen/Qwen3-0.6B")
        mixed = {**RUN, "model-profile": "mixed"}
        backbones = [site_config(mixed, site).model_id for site in range(4)]
        self.assertEqual(backbones[:3], [entry[0] for entry in MODEL_PROFILES["mixed"]])
        self.assertEqual(backbones[3], backbones[0])
        self.assertEqual({site_config(mixed, site).shape for site in range(3)}, {(4, 64, 8)})
        with self.assertRaises(ValueError):
            site_config({**RUN, "model-profile": "unknown"}, 0)


if __name__ == "__main__":
    unittest.main()
