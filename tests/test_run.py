import tempfile
import unittest
from pathlib import Path

import numpy as np

from lab5.data import Post
from lab5.run import detailed, export_predictions, paired


class EvaluationTests(unittest.TestCase):
    def test_class_order_and_support(self):
        report = detailed([0, 0, 1, 2], [2, 0, 1, 2])
        self.assertEqual(report["confusion"], [[1, 0, 1], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(report["classes"]["negative"]["support"], 2)
        self.assertEqual(report["accuracy"], 0.75)

    def test_grouped_bootstrap(self):
        targets = np.array([0, 1, 2] * 10)
        groups = np.arange(30) // 3
        same = paired(targets, targets, targets, groups, 120)
        self.assertEqual(same["macro_f1_delta_ci95"], [0.0, 0.0])
        gains = paired(targets, (targets + 1) % 3, targets, groups, 105)
        self.assertEqual(gains["macro_f1_delta_ci95"], [1.0, 1.0])
        self.assertEqual(gains["fixed"], 30)

    def test_submission_only_changes_labels(self):
        posts = [Post(g, "null", "", Path(), "", "utf8") for g in ("2", "01", "9")]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test_with_label.txt"
            export_predictions(path, posts, [2, 0, 1])
            self.assertEqual(path.read_bytes(), b"guid,tag\n2,positive\n01,negative\n9,neutral\n")
            for invalid in ([1, 2], [-1, 0, 2], [3, 0, 2]):
                with self.assertRaises(ValueError):
                    export_predictions(path, posts, invalid)
