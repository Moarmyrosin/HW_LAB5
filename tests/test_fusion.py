import unittest
from pathlib import Path

import numpy as np

from lab5.data import LABELS, Post
from lab5.fusion import VARIANTS, kernels, ridge, scores, select, tune


class FusionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.y = np.arange(90) % 3
        self.posts = [Post(str(i), LABELS[t], f"post #{LABELS[t]}", Path(), str(i), "utf8")
                      for i, t in enumerate(self.y)]
        self.features = {k: rng.normal(size=(90, 6)).astype("float32")
                         for k in ("roberta", "center", "full")}
        self.features["sentiment"] = np.eye(3)[self.y]

    def test_query_does_not_change_train_features(self):
        fit, query = np.arange(60), np.arange(60, 90)
        base = kernels(self.posts, self.features, fit, query)
        self.features["full"][query] *= -1
        other = kernels(self.posts, self.features, fit, query)
        for name in base:
            np.testing.assert_allclose(base[name][:60], other[name][:60])
        np.testing.assert_allclose(base["text"], other["text"])
        self.assertFalse(np.allclose(base["early"], other["early"]))
        result = scores(base, self.y[fit], (1.0, 0.5))
        self.assertEqual(set(result), set(VARIANTS))
        self.assertTrue(all(s.shape == (30, 3) for s in result.values()))

    def test_ridge_matches_primal_weighted_fit(self):
        x = np.column_stack([self.features["roberta"], np.ones(90)])
        y = self.y[:55]
        w = 55 / (3 * np.bincount(y)[y])
        xtw = x[:55].T * w
        beta = np.linalg.solve(xtw @ x[:55] + np.eye(x.shape[1]), xtw @ np.eye(3)[y])
        s = ridge(x[:, :-1] @ x[:55, :-1].T, y, 1.0, 1.0)
        np.testing.assert_allclose(s, x[55:] @ beta, atol=1e-10)

    def test_tuning_excludes_outer_labels(self):
        def run():
            return tune(self.posts, self.features, self.y, np.arange(90), np.arange(72),
                        grid=[(1.0, 0.0)])
        rows = run()
        self.y[72:] = 0
        self.assertEqual(rows, run())
        self.assertEqual(len(rows), len(VARIANTS))
        self.assertIn(select(rows)["model"], ("early", "late", "interaction"))
