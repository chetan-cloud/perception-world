import unittest

import numpy as np

from perception.reconstruction.incremental import (
    compact_redundant_indices, conservative_merge, seed_pixel_layers, shared_seed_alignment,
)


def fixture(views, depth):
    identity = np.eye(3)
    w2c = np.column_stack((identity,np.zeros(3)))
    return dict(depth=np.full((views,9,9),depth), confidence=np.ones((views,9,9)),
                image_bounds=np.tile([0,0,9,9,9,9],(views,1)),
                intrinsics=np.stack([identity]*views),
                world_to_camera=np.stack([w2c]*views))


class IncrementalTests(unittest.TestCase):
    def test_fixed_sequential_budget_keeps_identical_additions(self):
        from scripts.sequential_replay import fixed_clouds
        seed = np.array([[0.,0.,0.],[0.,0.,0.],[1.,0.,0.],[1.,0.,0.],[2.,0.,0.]])
        fourth,fifth = np.array([[3.,0.,0.]]),np.array([[4.,0.,0.]])
        for layer in (None,[np.array([0,0,1,1,2])]):
            first,second = fixed_clouds(seed,fourth,fifth,seed_layers=layer)
            self.assertEqual((len(first),len(second)),(5,5))
            np.testing.assert_array_equal(first[-1:],fourth)
            np.testing.assert_array_equal(second[-2:],np.concatenate((fourth,fifth)))
            self.assertTrue(all(tuple(p) in set(map(tuple,first[:-1])) for p in second[:-2]))
        first,second = fixed_clouds(seed,seed[:0],seed[:0])
        np.testing.assert_array_equal(first,seed)
        np.testing.assert_array_equal(second,seed)
        with self.assertRaises(ValueError):
            fixed_clouds(seed,seed,fifth)

    def test_next_update_appends_only_points_from_the_newest_view(self):
        base = fixture(3,2.)
        base["points"] = np.array([[4.,4.,2.],[10.,10.,2.]])
        extra = fixture(5,2.)
        extra["points"] = np.array([[12.,12.,2.],[14.,14.,2.]])
        extra["source_view"] = np.array([3,4])
        merged,diag = conservative_merge(base,extra,radius=0)
        np.testing.assert_array_equal(merged[:2],base["points"])
        np.testing.assert_allclose(merged[2:],extra["points"][1:],atol=1e-9)
        self.assertEqual(diag["accepted_points"],1)

    def test_compaction_first_preserves_projected_pixel_depth_layers(self):
        points = np.array([[0.,0.,2.],[0.,0.,2.03],[1.,0.,2.],[1.05,0.,2.]])
        base = fixture(3,2.)
        base["points"] = points
        layers = seed_pixel_layers(base)
        self.assertNotEqual(layers[0][0],layers[0][1])
        self.assertEqual(layers[0][2],layers[0][3])
        keep = compact_redundant_indices(points,3,seed_layers=layers)
        self.assertIn(0,keep)
        self.assertIn(1,keep)
        self.assertEqual(sum(i in keep for i in (2,3)),1)

    def test_compaction_keeps_witnesses_and_isolated_points(self):
        points = np.array([[0.,0.,0.],[0.,0.,0.],[1.,0.,0.],[1.01,0.,0.],[20.,0.,0.]])
        keep = compact_redundant_indices(points,3)
        self.assertEqual(len(keep),3)
        self.assertIn(4,keep)
        self.assertEqual(sum(i in keep for i in (0,1)),1)
        self.assertEqual(sum(i in keep for i in (2,3)),1)
        np.testing.assert_array_equal(keep,compact_redundant_indices(points,3))
        np.testing.assert_array_equal(compact_redundant_indices(points,5),np.arange(5))
        with self.assertRaises(ValueError):
            compact_redundant_indices(points,0)

    def test_registration_uses_predicted_seed_scale(self):
        b,e = fixture(3,2.),fixture(4,1.)
        scale,rot,t,residual = shared_seed_alignment(b,e)
        self.assertAlmostEqual(scale,2.)
        np.testing.assert_allclose(rot,np.eye(3),atol=1e-10)
        np.testing.assert_allclose(t,np.zeros(3),atol=1e-10)
        self.assertLess(residual.max(),1e-8)

    def test_merge_keeps_original_and_rejects_nonfourth_points(self):
        b,e = fixture(3,2.),fixture(4,2.)
        b["points"] = np.array([[4.,4.,2.]])
        e["points"] = np.array([[4.,4.,2.],[12.,12.,2.],[14.,14.,2.]])
        e["source_view"] = np.array([3,3,1])
        out,report = conservative_merge(b,e,radius=1)
        np.testing.assert_allclose(out,np.array([[4.,4.,2.],[12.,12.,2.]]),atol=1e-9)
        self.assertEqual(report["candidate_points"],2)
        self.assertEqual(report["accepted_points"],1)

    def test_equal_budget_reserves_same_space_in_each_arm(self):
        from scripts.incremental_replay import matched_indices
        core, full, adds, budget, reserve = matched_indices(50,[49,44],[10,8],cap=45)
        self.assertEqual((budget,reserve,len(core)),(44,8,36))
        self.assertEqual([len(x) for x in full],[44,44])
        self.assertEqual([len(x) for x in adds],[8,8])
        np.testing.assert_array_equal(core,matched_indices(50,[49,44],[10,8],cap=45)[0])
        self.assertEqual(matched_indices(3,[3,2],[7,0])[3:],(2,0))
        with self.assertRaises(ValueError):
            matched_indices(0,[1,1],[0,0])
