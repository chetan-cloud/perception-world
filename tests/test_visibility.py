import unittest

import numpy as np

from perception.reconstruction.visibility import score_visibility, visibility_classes


class VisibilityTests(unittest.TestCase):
    def test_reference_classes_partition_valid_truth(self):
        truth = np.array([[2., 2., 2., 2., np.nan, 0.]])
        reference = np.array([[2.01, 1.9, 2.1, np.inf, 2., 2.]])
        classes = visibility_classes(reference, truth)
        for i, mask in enumerate(classes.values()):
            self.assertEqual(np.flatnonzero(mask).tolist(), [i])
        with self.assertRaises(ValueError):
            visibility_classes(reference, truth, np.nan)

    def test_distance_uses_nearest_shared_seed_and_does_not_hide_missing_model_pixels(self):
        depth = np.full((5, 5), 2.)
        origin, other = np.eye(4), np.eye(4)
        other[0, 3] = 1.
        near, far = other.copy(), other.copy()
        near[0, 3] = 1.1
        far[0, 3] = 1.8
        truth = np.stack([depth]*3)
        model = truth.copy()
        model[0, 0, :2] = [np.inf, 2.2]
        report = score_visibility(np.stack([depth]*2), np.stack([origin, other]),
                                  truth, np.stack([origin, near, far]), {"test": model},
                                  intrinsics=np.eye(3))
        self.assertEqual(report["strata"], {"near": [0, 1], "far": [2]})
        self.assertAlmostEqual(report["by_view"][1]["nearest_seed_translation_m"], .1)
        stats = report["by_view"][0]["model_by_reference_class"]["test"]["seed_agrees"]
        self.assertEqual((stats["measured"], stats["projected"], stats["within_5cm"], stats["behind"]),
                         (25, 24, 23, 1))
        for view in report["by_view"]:
            self.assertEqual(sum(row["measured"] for row in
                view["model_by_reference_class"]["test"].values()), 25)
