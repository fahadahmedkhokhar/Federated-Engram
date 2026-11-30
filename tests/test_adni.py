import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from federated_engram.adni.cohort import diagnosis, link
from federated_engram.adni.export import CONFIGURATIONS, messages, verify_shard
from federated_engram.adni.partition import assign_clients, split_people


class ADNIPreparationTests(unittest.TestCase):
    def test_dementia_needs_phase_specific_alzheimer_etiology(self):
        frame = pd.DataFrame({
            "PHASE": ["ADNI1", "ADNI1", "ADNI1", "ADNI2", "ADNI3", "ADNI4", "ADNI4", "ADNI4", "TEAM"],
            "DIAGNOSIS": [3, 3, 3, 3, 3, 3, 2, 1, 10],
            "DXAD": [1, 1, None, 1, None, None, None, None, None],
            "DXDDUE": [None, None, None, None, 2, 1, None, None, None],
            "DXOTHDEM": [None, 1, None, None, None, None, None, None, None],
        })
        self.assertEqual(diagnosis(frame).tolist(),
                         ["AD", "Other dementia", "Unspecified dementia", "Unspecified dementia",
                          "Other dementia", "AD", "MCI", "CN", "Unknown"])

    def test_visit_link_rejects_wrong_visit_future_results_and_ties(self):
        day = pd.Timestamp("2024-01-15")
        anchors = pd.DataFrame({"RID": [1, 1, 2], "visit": ["bl", "m06", "bl"], "date": [day] * 3})
        candidates = pd.DataFrame([
            (1, "bl", day, day, 10),
            (1, "m06", day, day + pd.Timedelta(days=1), 20),
            (1, "m06", day + pd.Timedelta(days=1), day + pd.Timedelta(days=1), 30),
            (2, "bl", day, day, 40),
            (2, "bl", day, day, 50),
        ], columns=["RID", "visit", "measured", "available", "score"])
        winners, audit = link(anchors, candidates, ["RID", "visit"], 30, availability=True)
        self.assertEqual(winners.score.to_dict(), {0: 10})
        self.assertEqual(audit["ambiguous_visits"], 1)
        self.assertEqual(audit["outside_time_window_or_unavailable_visits"], 1)

    def test_fixed_seed_partitions_assign_one_client_per_person(self):
        people = pd.DataFrame({"category": ["AD", "CN"] * 400}, index=range(800))
        splits = split_people(people, [0.70, 0.15, 0.15], 42)
        self.assertEqual(splits.value_counts().to_dict(), {"train": 560, "validation": 120, "test": 120})
        for alpha in (0.1, 0.5, 1.0):
            clients, _ = assign_clients(people, splits, alpha, 42)
            repeated, _ = assign_clients(people, splits, alpha, 42)
            pd.testing.assert_series_equal(clients, repeated)
            self.assertTrue(clients.index.is_unique)
            self.assertTrue(pd.crosstab(splits, clients).gt(0).all().all())

    def test_export_roundtrip_and_missing_values(self):
        features = CONFIGURATIONS["without_cognitive"]
        row = dict.fromkeys(features)
        row.update(age=72, target="Elevated")
        chat = messages(row, features)
        self.assertIn("Approximate age in years is 72.", chat[1]["content"])
        self.assertNotIn("Reported sex", chat[1]["content"])
        self.assertNotIn("Elevated", chat[1]["content"])
        with tempfile.TemporaryDirectory() as directory:
            table = Path(directory) / "shard.parquet"
            text = Path(directory) / "shard.jsonl"
            pd.DataFrame([row]).to_parquet(table, index=False)
            text.write_text(json.dumps({"messages": chat}) + "\n")
            self.assertEqual(verify_shard(table, text, features), 1)
            chat[-1]["content"] = "Not elevated"
            text.write_text(json.dumps({"messages": chat}) + "\n")
            with self.assertRaisesRegex(ValueError, "disagree"):
                verify_shard(table, text, features)
