import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from perception.reconstruction.benchmark import TUM_FR3_K, camera_points
from scripts.office_photo_compare import compare


class OfficePhotoTests(unittest.TestCase):
    def test_evaluate_only_scores_matched_holdout_without_gpu(self):
        d = np.full((9,9), 2.)
        y,x=np.indices(d.shape)
        pts=camera_points(x.ravel(),y.ravel(),d.ravel(),TUM_FR3_K)
        depth=np.stack([d]*4)
        pose=np.eye(4)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for index, arm in enumerate(("gap","sweep")):
                p=root/arm
                raw=p/"reconstruction"
                raw.mkdir(parents=True)
                (p/"frames.json").write_text(json.dumps({"frames":[{"rgb_index":i} for i in (0,1,2,3+index,5,6)]}))
                (raw/"reconstruction.json").write_text("{}")
                np.savez(raw/"geometry.npz",points=pts,depth=depth,confidence=np.ones_like(depth),
                    world_to_camera=np.stack([pose[:3]]*4),intrinsics=np.stack([TUM_FR3_K]*4),
                    image_bounds=np.tile([0,0,9,9,9,9],(4,1)))
                np.savez(p/"measured.npz",input_depth_m=depth,input_c2w=np.stack([pose]*4),
                    heldout_depth_m=np.stack([d,d]),heldout_c2w=np.stack([pose,pose]))
            result=compare(root,evaluate_only=True)
            self.assertEqual(result["shared_pixels"],162)
            self.assertEqual(result["heldout_views"],2)
            self.assertAlmostEqual(result["gap"]["paired"]["mae_m"],0.)
            self.assertEqual(result["sweep"]["coverage"],1.)
            self.assertEqual(result["visibility"]["strata"], {"near": [0, 1], "far": []})
            row = result["visibility"]["by_view"][0]["model_by_reference_class"]["gap"]["seed_agrees"]
            self.assertEqual((row["measured"], row["within_5cm"]), (81, 81))
