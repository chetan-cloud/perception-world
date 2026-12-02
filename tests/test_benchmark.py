import unittest

import numpy as np

from perception.reconstruction.benchmark import compare_depth, fit_similarity, render_depth


class BenchmarkTests(unittest.TestCase):
    def test_alignment_recovers_known_scale_pose_with_outliers(self):
        rng=np.random.default_rng(4)
        x=rng.normal(size=(200,3))
        R=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        t=np.array([1.,2.,3.])
        y=x@R.T*2.5+t
        y[::10] += 2
        s,r,b,_=fit_similarity(x,y)
        np.testing.assert_allclose(s,2.5,atol=1e-10)
        np.testing.assert_allclose(r,R,atol=1e-10)
        np.testing.assert_allclose(b,t,atol=1e-10)

    def test_depth_buffer_keeps_nearest_positive_point(self):
        pts=np.array([[0.,0.,3.],[0.,0.,2.],[0.,0.,-1.]])
        K=np.array([[1.,0.,1.],[0.,1.,1.],[0.,0.,1.]])
        d=render_depth(pts,np.eye(4),K,(3,3))
        self.assertEqual(float(d[1,1]),2.)
        self.assertEqual(int(np.isfinite(d).sum()),1)

    def test_removing_coverage_cannot_game_paired_metric(self):
        gt=np.array([[2.,2.,0.]])
        raw=np.array([[2.,8.,1.]])
        clean=np.array([[2.,np.inf,1.]])
        r=compare_depth(raw,clean,gt)
        self.assertEqual(r['raw']['coverage'],1.)
        self.assertEqual(r['filtered']['coverage'],.5)
        self.assertEqual(r['raw']['paired']['mae_m'],0.)
        self.assertEqual(r['filtered']['paired']['mae_m'],0.)
        self.assertEqual(r['filtered']['accurate_coverage']['within_5cm'],.5)


class VisibilityTests(unittest.TestCase):
    def test_edge_and_missing_depth_are_not_smooth_interior(self):
        from perception.reconstruction.benchmark import depth_regions, visibility_summary

        truth=np.full((9,9),2.)
        truth[:,5:]=3.
        truth[2,2]=0.
        interior,boundary=depth_regions(truth)
        self.assertFalse(interior[4,4])
        self.assertTrue(boundary[4,4])
        self.assertFalse(interior[2,3])
        self.assertTrue(interior[6,2])
        estimate=truth.copy()
        estimate[6,2]=2.2
        estimate[6,3]=1.8
        estimate[7,2]=np.inf
        stats=visibility_summary(estimate,truth)
        self.assertEqual(stats["interior"]["behind"],1)
        self.assertEqual(stats["interior"]["in_front"],1)
        self.assertEqual(stats["interior"]["measured"]-stats["interior"]["projected"],1)
        self.assertEqual(stats["edge_or_missing_neighbor"]["in_front"],0)
