import unittest

import numpy as np

from lab5.fusion import interaction_scores, predict_blend
from lab5.study import compare, controls


class StudyTests(unittest.TestCase):
    def test_control_axes_and_reference(self):
        rng = np.random.default_rng(24)
        y = np.arange(60) % 3
        xs = [rng.normal(size=(60, 8)) for _ in range(2)]
        matrices = {n: x @ x[:45].T for n, x in zip(("text", "image"), xs)}
        params = dict(alpha=1., power=1., share=0.45, interaction=0.5)
        pred = predict_blend(matrices, y[:45], params)
        raw = interaction_scores(matrices, y[:45], params)
        np.testing.assert_array_equal(pred, raw.argmax(1))
        rows = controls(matrices, y[:45], y[45:], np.arange(15), params, params)
        self.assertEqual(rows[0]["delta"], 0)
        self.assertEqual(rows[0]["correct"], int((pred == y[45:]).sum()))
        self.assertEqual([r["share"] for r in rows[:3]], [0.45] * 3)
        self.assertEqual([r["interaction"] for r in rows[:3]], [0.5, 0, 0.25])
        self.assertEqual(rows[3]["interaction"], rows[0]["interaction"])

    def test_delta_sign(self):
        y = np.arange(30) % 3
        stats = compare(y, np.arange(30) // 3, y, (y + 1) % 3)
        self.assertEqual((stats["fixed"], stats["broken"]), (30, 0))
        self.assertEqual((stats["delta"], stats["ci_low"], stats["ci_high"]), (1, 1, 1))
