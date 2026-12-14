"""Presentation regressions that can be checked without the dataset."""

from io import BytesIO
from itertools import combinations
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from scripts.evaluation_figures.plots import example, points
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

    def test_operating_point_callouts_keep_text_and_badges_separate_at_image_edges(self):
        source = BytesIO()
        Image.new("RGB", (640, 640), "white").save(source, "PNG")
        edge_box = {"bbox": [612, 613, 28, 27], "category_id": 1}
        groups = {
            "tp": [{**edge_box, "score": .9375}, {"bbox": [0, 0, 20, 20], "category_id": 2, "score": .8}],
            "fp": [{**edge_box, "score": .5175}, {**edge_box, "score": .3}],
            "fn": [edge_box, {"bbox": [0, 0, 20, 20], "category_id": 2}],
        }
        names = {1: "A long pharmaceutical class name at the edge of the layout", 2: "White"}
        badges, text = [], []
        original_badge = ImageDraw.ImageDraw.rounded_rectangle
        original_text = ImageDraw.ImageDraw.text

        def capture_badge(draw, bounds, *args, **kwargs):
            badges.append(bounds)
            return original_badge(draw, bounds, *args, **kwargs)

        def capture_text(draw, xy, label, *args, **kwargs):
            text.append((label, draw.textbbox(xy, label, font=kwargs.get("font"), anchor=kwargs.get("anchor"))))
            return original_text(draw, xy, label, *args, **kwargs)

        def disjoint(first, second):
            return first[2] <= second[0] or second[2] <= first[0] or first[3] <= second[1] or second[3] <= first[1]

        with patch.object(ImageDraw.ImageDraw, "rounded_rectangle", capture_badge), \
                patch.object(ImageDraw.ImageDraw, "text", capture_text):
            image = example(source.getvalue(), {"id": 0, "width": 640, "height": 640}, groups, names, "Synthetic edge cases")

        self.assertEqual(len(badges), 12)
        in_photo = [box for box in badges if box[0] < 560]
        self.assertEqual(len(in_photo), 6)
        self.assertTrue(all(16 <= x0 < x1 <= 560 and 62 <= y0 < y1 <= 606 for x0, y0, x1, y1 in in_photo))
        self.assertTrue(all(disjoint(a, b) for a, b in combinations(badges, 2)))
        self.assertTrue(all(0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height
                            for _, (x0, y0, x1, y1) in text))
        key = [(label, box) for label, box in text if label.startswith(("TP ·", "FP ·", "FN ·",
                                                                      "Prediction score", "Ground truth"))]
        self.assertTrue(all(disjoint(a, b) for (_, a), (_, b) in combinations(key, 2)))
        self.assertEqual(sum(label.startswith("Prediction score") for label, _ in key), 4)
        self.assertEqual(sum(label.startswith("Ground truth") for label, _ in key), 2)
        for label in ("TP", "FP", "FN"):
            self.assertIn(f"{label} · {names[1]}", [value for value, _ in key])
        self.assertIn("Prediction score 0.9375", [value for value, _ in key])
        self.assertIn("Prediction score 0.5175", [value for value, _ in key])
