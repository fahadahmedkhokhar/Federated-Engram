import unittest

import numpy as np

from federated_engram.adni.evaluate import metrics, threshold_from_validation


class ADNIEvaluationTests(unittest.TestCase):
    def test_validation_threshold_and_positive_class_metrics(self):
        validation = threshold_from_validation(
            np.array([0.15, 0.3, 0.45, 0.9]), np.array([0, 0, 1, 1])
        )
        self.assertEqual(validation, 0.45)
        result = metrics(np.array([0.1, 0.8, 0.3, 0.6]), np.array([0, 0, 1, 1]), validation)
        self.assertEqual([result[name] for name in ("tp", "tn", "fp", "fn")], [1, 1, 1, 1])
        self.assertEqual([result[name] for name in ("accuracy", "precision", "recall", "f1")],
                         [0.5, 0.5, 0.5, 0.5])

    def test_absent_positive_class_does_not_invent_recall_or_auc(self):
        result = metrics(np.array([0.1, 0.2]), np.array([0, 0]), 0.5)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertIsNone(result["recall"])
        self.assertIsNone(result["auroc"])
