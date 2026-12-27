"""Check the published experiment without redistributing the course dataset."""

import csv
import json
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from lab5.data import LABELS
from lab5.fusion import BLENDS, GRID, VARIANTS


ROOT = Path(__file__).resolve().parents[1] / "results"


def table(filename):
    with (ROOT / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@unittest.skipUnless((ROOT / "metrics.json").exists(), "No published run")
class PublishedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))

    def test_validation_metrics(self):
        self.assertEqual(self.metrics["labels"], list(LABELS))
        support = [self.metrics["data"]["validation"][k] for k in LABELS]
        for family in ("matched", "individually_tuned"):
            for result in self.metrics["validation"][family].values():
                cm = np.array(result["confusion"])
                self.assertEqual(list(cm.sum(axis=1)), support)
                self.assertAlmostEqual(cm.trace() / cm.sum(), result["accuracy"])
                f1 = 2 * cm.diagonal() / (cm.sum(axis=0) + cm.sum(axis=1))
                self.assertAlmostEqual(f1.mean(), result["macro_f1"])

    def test_selected_by_cv(self):
        self.assertEqual(len(table("cv.csv")), len(VARIANTS) * len(GRID))
        weights = table("weights.csv")
        self.assertEqual(len(weights), len(BLENDS))
        best = max(weights, key=lambda r: (float(r["macro_f1"]), float(r["accuracy"])))
        self.assertEqual(best, {k: str(v) for k, v in self.metrics["selected_cv"].items()})

    def test_prediction_counts(self):
        predictions = table("test_with_label.txt")
        self.assertEqual(len(predictions), self.metrics["data"]["unlabeled"])
        self.assertEqual(len(set(r["guid"] for r in predictions)), len(predictions))
        counts = Counter(r["tag"] for r in predictions)
        self.assertTrue(set(counts) <= set(LABELS))
        self.assertEqual(counts, self.metrics["test_prediction_counts"])
