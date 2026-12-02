import unittest

import numpy as np

from scripts.three_seed_ablation import score_transitions


class ThreeSeedTests(unittest.TestCase):
    def test_scores_distinguish_gained_and_lost_pixels(self):
        truth = np.array([[[2., 2., 2., 0.]], [[2., 2., np.nan, 2.]]])
        seed = np.array([[[2., 8., np.inf, 2.]], [[2., 2., 2., 0.]]])
        gap = np.array([[[np.inf, 2., 2., 2.]], [[2., np.inf, 2., 2.]]])
        out = score_transitions({"seed_only": seed, "gap": gap, "sweep": seed}, truth, [True, False])
        self.assertEqual(out["all"]["measured"], 6)
        self.assertEqual(out["all"]["models"]["seed_only"]["accurate_pct"], 50.)
        self.assertEqual(out["all"]["models"]["gap"], dict(accurate_pct=100*4/6,gained=3,lost=2))
        self.assertEqual(out["near"]["models"]["gap"]["gained"], 2)
        self.assertEqual(out["far"]["models"]["gap"]["lost"], 1)
        only_near = score_transitions({"seed_only": seed, "gap": gap, "sweep": seed}, truth, [True, True])
        self.assertIsNone(only_near["far"]["models"]["gap"]["accurate_pct"])

    def test_evaluate_only_scores_saved_geometry(self):
        import json
        from pathlib import Path
        import tempfile

        from perception.reconstruction.benchmark import TUM_FR3_K, camera_points
        from scripts.three_seed_ablation import evaluate

        depth = np.full((7, 7), 2.)
        y, x = np.indices(depth.shape)
        points = camera_points(x.ravel(), y.ravel(), depth.ravel(), TUM_FR3_K)
        pose = np.eye(4)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, size in (("seed_only", 3), ("gap", 4), ("sweep", 4)):
                dest = root/name/"reconstruction"
                dest.mkdir(parents=True)
                z = np.stack([depth]*size)
                np.savez(dest/"geometry.npz", points=points, depth=z, confidence=np.ones_like(z),
                         world_to_camera=np.stack([pose[:3]]*size), intrinsics=np.stack([TUM_FR3_K]*size),
                         image_bounds=np.tile([0,0,7,7,7,7],(size,1)))
                (dest.parent/"input_rgb").mkdir()
                for i in range(3):
                    (dest.parent/"input_rgb"/f"{i:02d}.png").write_bytes(bytes([i]))
                if name == "seed_only":
                    continue
                manifest = (0,1,2,3 if name=="gap" else 4,5)
                (dest.parent/"frames.json").write_text(json.dumps({"frames":[{"rgb_index": i} for i in manifest]}))
                np.savez(dest.parent/"measured.npz", input_depth_m=z, input_c2w=np.stack([pose]*size),
                         heldout_depth_m=depth, heldout_c2w=pose)
            r = evaluate(root, evaluate_only=True)
            self.assertEqual(r["scores"]["all"]["models"]["gap"],
                             dict(accurate_pct=100., gained=0, lost=0))
            self.assertEqual(r["scores"]["near"]["measured"], 49)
            self.assertEqual(r["scores"]["far"]["measured"], 0)
            (root/"sweep"/"input_rgb"/"01.png").write_bytes(b"not shared")
            with self.assertRaisesRegex(ValueError, "RGB seed differs"):
                evaluate(root, evaluate_only=True)
