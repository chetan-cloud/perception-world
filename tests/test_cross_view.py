import tempfile
import unittest
from pathlib import Path

import numpy as np

from perception.reconstruction.cross_view import (
    AMBIGUOUS, CONTRADICTS, OCCLUDED, SUPPORT, UNKNOWN, assess, run,
)


def scene():
    points = np.array([[0.,0.,2.], [0.,0.,1.], [0.,0.,3.], [30.,0.,2.]])
    source = np.zeros(len(points), dtype=int)
    d = np.full((3,9,9), 2.)
    c = np.ones_like(d)
    cams = np.repeat(np.eye(4)[None,:3],3,axis=0)
    cams[1,0,3] = .1
    k = np.repeat(np.array([[2.,0.,4.],[0.,2.,4.],[0.,0.,1.]])[None],3,axis=0)
    bounds = np.repeat(np.array([[0.,0.,9.,9.,9.,9.]]),3,axis=0)
    return points,source,d,c,cams,k,bounds


class CrossViewTests(unittest.TestCase):
    def test_support_contradiction_occlusion_and_unknown(self):
        votes, flags = assess(*scene())
        self.assertTrue((votes[:,0] == UNKNOWN).all())
        np.testing.assert_array_equal(votes[:,1], [SUPPORT, CONTRADICTS, OCCLUDED, UNKNOWN])
        np.testing.assert_array_equal(flags,[False, True, False, False])

    def test_one_contradiction_and_one_occlusion_do_not_flag(self):
        points,src,d,c,cams,k,bounds = scene()
        d[2] = .5
        votes, flags = assess(points,src,d,c,cams,k,bounds)
        np.testing.assert_array_equal(votes[1],[UNKNOWN,CONTRADICTS,OCCLUDED])
        self.assertFalse(flags.any())

    def test_depth_edges_and_missing_pixels_are_not_contradictions(self):
        points,src,d,c,cams,k,bounds = scene()
        d[1,3:6,3] = .5
        d[2,3:6,3:6] = np.nan
        votes,flags = assess(points,src,d,c,cams,k,bounds)
        np.testing.assert_array_equal(votes[1],[UNKNOWN,AMBIGUOUS,UNKNOWN])
        self.assertFalse(flags.any())

    def test_relative_tolerance_is_scale_invariant(self):
        points,src,d,c,cams,k,bounds = scene()
        original = assess(points,src,d,c,cams,k,bounds)
        cams[:,:,3] *= 100
        scaled = assess(points*100,src,d*100,c,cams,k,bounds)
        for a,b in zip(original, scaled): np.testing.assert_array_equal(a,b)

    def test_export_keeps_source_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root/'raw'; raw.mkdir()
            p = raw/'geometry.npz'
            np.savez(p, **dict(zip(
                ("points","source_view","depth","confidence","world_to_camera","intrinsics","image_bounds"),
                scene())))
            before = p.read_bytes()
            result = run(p,root/'diagnostics')
            self.assertEqual(result['candidates'],1)
            self.assertEqual(p.read_bytes(),before)
            with np.load(root/'diagnostics'/'cross_view.npz') as out:
                np.testing.assert_array_equal(out['candidate_indices'],[1])
