import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from federated_engram.nacc.cohort import CONFIGURATIONS, FAQ, LABELS, category, clean
from federated_engram.nacc.evaluate import metrics
from federated_engram.nacc.export import messages, verify_shard
from federated_engram.nacc.partition import SPLITS, clients, split_people


def source_rows(**overrides) -> pd.DataFrame:
    row = {"NACCAGE": 75, "NACCSEX": 2, "EDUC": 16, "NACCNE4S": 1, "NACCBMI": 25.04,
           "NACCGDS": 2, "NACCMMSE": 27, "NACCMOCA": -4, "CDRSUM": 0.5, "HYPERTEN": 1,
           "DIABETES": 0, "CBSTROKE": 9, **{name: 0 for name in FAQ},
           **dict.fromkeys(("DEL", "HALL", "AGIT", "DEPD", "ANX", "ELAT", "APA", "DISN",
                            "IRR", "MOT", "NITE", "APP"), 0)}
    row.update(overrides)
    return pd.DataFrame([row])


class NACCPreparationTests(unittest.TestCase):
    def test_categories_need_normal_status_or_dementia_with_supported_etiology(self):
        frame = pd.DataFrame({"NACCUDSD": [1, 4, 4, 4, 4, 4, 4, 4, 3, 4, 2],
                              "NACCETPR": [88, 1, 2, 4, 5, 7, 8, 30, 1, 99, 88]})
        self.assertEqual(category(frame).tolist(),
                         [LABELS[0], LABELS[1], LABELS[2], LABELS[3], LABELS[3], LABELS[3], LABELS[4],
                          pd.NA, pd.NA, pd.NA, pd.NA])

    def test_missing_codes_become_missing(self):
        features = clean(source_rows(NACCMMSE=98, EDUC=99, NACCNE4S=9, BILLS=8)).iloc[0]
        self.assertTrue(pd.isna(features.mmse) and pd.isna(features.moca))
        self.assertTrue(pd.isna(features.education) and pd.isna(features.apoe4))
        self.assertTrue(pd.isna(features.faq))  # incomplete FAQ gives no total
        self.assertTrue(pd.isna(features.stroke))
        self.assertEqual((features.sex, features.bmi, features.hypertension), ("Female", 25.0, 1))
        self.assertEqual(clean(source_rows()).iloc[0].faq, 0)

    def test_small_centers_pool_and_splits_stay_within_strata(self):
        centers = [10] * 300 + [20] * 150 + [30] * 60 + [40] * 50
        people = pd.DataFrame({"NACCADC": centers,
                               "category": [LABELS[i % 3] for i in range(len(centers))]},
                              index=[f"p{i}" for i in range(len(centers))])
        people["client"], summary = clients(people, 100)
        self.assertEqual(summary["clients"], ["center_10", "center_20", "other_centers"])
        splits = split_people(people, [0.7, 0.15, 0.15], 42)
        pd.testing.assert_series_equal(splits, split_people(people, [0.7, 0.15, 0.15], 42))
        table = pd.crosstab([people.client, people.category], splits).reindex(columns=SPLITS)
        self.assertTrue(table.gt(0).all().all())
        self.assertEqual(table.loc[("center_10", LABELS[0])].tolist(), [70, 15, 15])

    def test_export_roundtrip_has_no_label_leak(self):
        features = CONFIGURATIONS["without_cognitive"]
        row = clean(source_rows()).iloc[0][list(features)].to_dict()
        row["target"] = LABELS[2]
        chat = messages(row, features)
        self.assertIn("Hypertension history: recent or active.", chat[1]["content"])
        self.assertNotIn("MMSE", chat[1]["content"])
        self.assertNotIn("Stroke history", chat[1]["content"])
        with tempfile.TemporaryDirectory() as directory:
            table, text = Path(directory) / "s.parquet", Path(directory) / "s.jsonl"
            pd.DataFrame([row]).to_parquet(table, index=False)
            text.write_text(json.dumps({"messages": chat}) + "\n")
            self.assertEqual(verify_shard(table, text, features), 1)
            chat[1]["content"] = chat[1]["content"].replace("Which", "Lewy body? Which")
            text.write_text(json.dumps({"messages": chat}) + "\n")
            with self.assertRaisesRegex(ValueError, "disagree"):
                verify_shard(table, text, features)


class NACCEvaluationTests(unittest.TestCase):
    def test_multiclass_metrics_ignore_absent_classes(self):
        probabilities = np.array([[0.8, 0.1, 0.1, 0, 0], [0.2, 0.7, 0.1, 0, 0],
                                  [0.1, 0.2, 0.7, 0, 0], [0.1, 0.6, 0.3, 0, 0]])
        result = metrics(probabilities, np.array([0, 1, 2, 2]))
        self.assertEqual(result["accuracy"], 0.75)
        self.assertAlmostEqual(result["balanced_accuracy"], (1 + 1 + 0.5) / 3)
        self.assertEqual(result["LBD_recall"], 0.5)
        self.assertTrue(np.isnan(result["FTLD_recall"]))
        self.assertEqual(result["dementia_auroc"], 1.0)


if __name__ == "__main__":
    unittest.main()
