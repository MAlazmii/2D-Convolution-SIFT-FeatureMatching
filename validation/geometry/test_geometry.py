"""Run with python -m unittest discover -s validation/geometry from the repo root."""
import json
import unittest
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import geometry_check as geo


class GeometryTests(unittest.TestCase):
    def test_forward_projection_and_boundary(self):
        src = np.array([[0., 0.], [2., 1.], [4., 2.], [6., 3.]])
        truth = np.array([[1., 0., 4.], [0., 1., 5.], [0., 0., 1.]])
        dst = src + [4., 5.] + np.array([[3., 0.], [0., -3.001], [0., 0.], [4., 0.]])
        counts = geo.score(src, dst, np.array([True, True, False, False]), truth)
        self.assertEqual(counts, dict(candidates=4, retained=2, correct_retained=1,
                                      incorrect_retained=1, correct_discarded=1,
                                      incorrect_discarded=1))

    def test_perspective_division(self):
        truth = np.array([[1., 0., 0.], [0., 1., 0.], [.1, 0., 1.]])
        src, dst = np.array([[10., 12.]]), np.array([[5., 6.]])
        self.assertEqual(geo.score(src, dst, np.array([True]), truth)["correct_retained"], 1)
        with self.assertRaises(ValueError):
            geo.score(src, dst, np.array([True]), np.zeros((3, 3)))

    def test_underdetermined_and_degenerate(self):
        for n in (0, 3, 5):
            locations = np.zeros((n, 2), dtype=float)
            self.assertFalse(geo.filter_geometry(locations, locations).any())

    def test_missing_descriptors(self):
        blank = np.zeros((128, 128), np.uint8)
        for method in ("SIFT", "ORB"):
            self.assertFalse(any(geo.evaluate(blank, blank, np.eye(3), method).values()))
        self.assertEqual(geo.ratio_matches(np.zeros((3, 8)), np.zeros((1, 8))), [])

    def test_ambiguous_neighbor_is_rejected(self):
        x = np.array([[1., 1.], [0., 0.]], np.float32)
        y = np.array([[1., 0.], [0., 0.], [1., 2.]], np.float32)
        match = geo.ratio_matches(x, y)
        self.assertEqual([(m.queryIdx, m.trainIdx) for m in match], [(1, 1)])

    def test_occlusion_changes_only_one_rectangle(self):
        a, b, h = geo.fixture(42, "perspective")
        a2, b2, h2 = geo.fixture(42, "perspective_occluded")
        np.testing.assert_array_equal(a, a2)
        np.testing.assert_array_equal(h, h2)
        self.assertTrue(np.any(b != b2))
        b[28:162, 24:166] = 127
        np.testing.assert_array_equal(b, b2)

    def test_live_pair_and_repository_matcher(self):
        cv2.setNumThreads(1)
        path = Path(__file__).resolve().parents[2] / "vision_utils.py"
        if path.is_file():
            from vision_utils import ratio_matches
        for method in ("SIFT", "ORB"):
            pair = geo.fixture(42, "perspective_occluded")
            result = geo.evaluate(*pair, method)
            self.assertGreater(result["correct_retained"], 50)
            self.assertGreater(result["correct_retained"] / result["retained"], .9)
            if path.is_file():
                self.assertEqual(geo.evaluate(*pair, method, ratio_matches), result)

    def test_recorded_totals_and_population(self):
        report = json.loads(Path(__file__).with_name("results.json").read_text())
        rows = report["rows"]
        self.assertEqual(len(rows), len(geo.SEEDS) * len(geo.CASES) * 2)
        for method in ("SIFT", "ORB"):
            sample = [row for row in rows if row["method"] == method]
            self.assertEqual({(r["case"], r["seed"]) for r in sample},
                             {(case, seed) for case in geo.CASES for seed in geo.SEEDS})
            total = Counter()
            for r in sample:
                self.assertEqual(r["correct_retained"] + r["incorrect_retained"], r["retained"])
                self.assertEqual(r["retained"] + r["correct_discarded"] +
                                 r["incorrect_discarded"], r["candidates"])
                total.update({k: r[k] for k in report["totals"][method]})
            self.assertEqual(total, report["totals"][method])


if __name__ == "__main__":
    unittest.main()
