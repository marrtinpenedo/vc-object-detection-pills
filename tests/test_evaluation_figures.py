"""Presentation regressions that can be checked without the dataset."""

import unittest

from scripts.evaluation_figures.plots import points
from scripts.evaluation_figures.style import edge_groups


class EvaluationFigureTest(unittest.TestCase):
    def test_sparse_validation_retains_native_steps(self):
        rows = [{"step": 78, "total_loss": 1.0}, {"step": 79, "val/map": .6},
                {"step": 80, "total_loss": .9}, {"step": 158, "val/map": .8}]
        self.assertEqual(points(rows, "val/map", scale=100), ([79, 158], [60., 80.]))

    def test_coincident_prefix_uses_exact_unshifted_coordinates(self):
        x = [1, 2, 3, 4]
        edges = edge_groups([
            ("control", x, [0., 0., .3, .4]),
            ("frozen", x, [0., 0., .3, .5]),
            ("nearby", x, [0., 1e-12, .3, .4]),
        ])
        self.assertEqual(edges, {
            ((1, 0.), (2, 0.)): ["control", "frozen"],
            ((2, 0.), (3, .3)): ["control", "frozen"],
            ((3, .3), (4, .4)): ["control", "nearby"],
        })

    def test_evaluations_in_same_seed_keep_distinct_paths(self):
        from scripts.evaluation_figures.__main__ import run_id

        phase = "experiments/exp-007-yolo-staged-transfer/results/phase-c/eval-c-s2028"
        self.assertEqual(run_id("", f"{phase}/freeze-25/predictions.json"), "phase-c/eval-c-s2028/freeze-25")
        self.assertEqual(run_id("", f"{phase}/freeze-30/predictions.json"), "phase-c/eval-c-s2028/freeze-30")
