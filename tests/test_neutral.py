import csv
import json
import unittest
from pathlib import Path

import numpy as np

from lab5.data import LABELS, Post
from lab5.neutral import MAX_ACCURACY_LOSS, calibrate, evaluate, gate, out_of_fold


class NeutralTests(unittest.TestCase):
    def test_gate_preserves_polarity_and_reference_ties(self):
        raw = np.array([[3, 2, 1], [1, 2, 3], [2, 2, 1], [1, 2, 2]])
        late = np.array([[0, 1, 3], [0, 3, 1], [1, 0, 3], [2, 1, 0]])
        np.testing.assert_array_equal(gate(raw, late, 0, 0), raw.argmax(1))
        np.testing.assert_array_equal(gate(raw, late, 1, 0), [0, 1, 0, 2])
        with self.assertRaises(ValueError):
            gate(raw, late, 1.5, 0)

    def test_selection_enforces_accuracy_and_reference(self):
        y = np.arange(90) % 3
        raw = np.eye(3)[y] * .03
        grid, selected = calibrate(y, raw, raw[:, ::-1])
        self.assertEqual(len(grid), 45)
        self.assertTrue(any(not row["eligible"] for row in grid))
        self.assertEqual(selected["reference"]["accuracy"], 1.)
        self.assertGreaterEqual(selected["calibrated"]["accuracy"], 1 - MAX_ACCURACY_LOSS)
        self.assertEqual(selected["offset_only"]["mix"], 0)

    def test_oof_never_reads_validation_labels(self):
        rng = np.random.default_rng(44)
        features = {k: rng.normal(size=(90, 5)).astype("float32")
                    for k in ("roberta", "center", "full", "sentiment")}
        y = np.arange(90) % 3
        posts = [Post(str(i), LABELS[t], f"sample {i % 7}", Path(), str(i), "utf8")
                 for i, t in enumerate(y)]
        args = posts, features, y, np.arange(90), np.arange(72)
        config = dict(alpha=1., power=1., share=.45, interaction=.5)
        first = out_of_fold(*args, config)
        y[72:] = 1
        for array in features.values():
            array[72:] *= -1
        np.testing.assert_allclose(first, out_of_fold(*args, config))

    def test_neutral_transitions_and_interval(self):
        y = np.array([0, 1, 2] * 6)
        late = np.eye(3)[y]
        raw = np.eye(3)[np.where(y == 1, 0, y)]
        choice = {"gate": {"mix": 1, "offset": 0}}
        result = evaluate(y, np.arange(len(y)) // 3, raw, late, choice)["gate"]
        changes = result["vs_reference"]
        self.assertEqual(changes["neutral_recovered"], 6)
        self.assertEqual(changes["neutral_lost"], 0)
        self.assertEqual(changes["neutral_f1_delta_ci95"], [1.0, 1.0])

    def test_published_search_and_confusion(self):
        root = Path(__file__).resolve().parents[1] / "results"
        if not (root / "neutral.json").exists():
            self.skipTest("No published neutral study")
        results = json.loads((root / "neutral.json").read_text(encoding="utf-8"))
        base = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(results["reference"]["validation"],
                         base["validation"]["matched"]["blend"])
        with (root / "neutral_cv.csv").open(encoding="utf-8") as stream:
            grid = list(csv.DictReader(stream))
        self.assertEqual(len(grid), 45)
        winner = max((r for r in grid if r["eligible"] == "True"),
                     key=lambda r: tuple(float(r[k]) for k in ("neutral_f1", "macro_f1", "accuracy")))
        self.assertEqual(winner, {k: str(v) for k, v in results["calibrated"]["training_oof"].items()})
        for item in results.values():
            cm = np.array(item["validation"]["confusion"])
            changes = item["vs_reference"]
            self.assertEqual(cm[1, 1] - results["reference"]["validation"]["confusion"][1][1],
                             changes["neutral_recovered"] - changes["neutral_lost"])
            self.assertEqual(changes["false_neutral"], cm[0, 1] + cm[2, 1])
