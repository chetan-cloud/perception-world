import unittest

import numpy as np

from perception.reconstruction.object_fusion import ObjectCloud, fuse_view
from scripts.object_fusion_smoke import fixture, run


def cloud(x, labels, normal=(0,0,1)):
    x = np.asarray(x,float)
    return ObjectCloud(x,np.asarray(labels),np.tile(normal,(len(x),1)),np.ones(len(x)))


class ObjectFusionTests(unittest.TestCase):
    def test_occluded_instances_stay_distinct_with_swapped_local_ids(self):
        base, _, views = fixture()
        self.assertGreater(np.sum(views[0].ids==7),0)
        self.assertLess(np.sum(views[0].ids==7),len(base.select(102).xyz))
        r = run()
        self.assertEqual(r["stored_counts"],{"0":231,"101":121,"102":121})
        self.assertEqual(r["point_count"],473)
        self.assertLess(r["mean_depth_error_mm"]["fused"]["all"],4)

    def test_background_boundary_and_normal_conflicts_abstain(self):
        base = cloud([[i,0,z] for z in (0,.04) for i in range(3)], [0]*3+[12]*3)
        # Equidistant from the surfaces. Proximity alone is not identity.
        ambiguous = cloud([[i,0,.02] for i in range(3)],[4]*3)
        # A perpendicular patch should not move the existing front surface.
        perpendicular = cloud([[i,0,.039] for i in range(3)],[8]*3,(0,1,0))
        # A background-labeled observation cannot refine an object either.
        wrong_background = cloud([[i,0,.039] for i in range(3)],[0]*3)
        for v in (ambiguous,perpendicular,wrong_background):
            out,r = fuse_view(base,v,radius=.05,separation=.005)
            self.assertFalse(r["assignments"])
            self.assertEqual(r["updated"],0)
            np.testing.assert_array_equal(out.xyz,base.xyz)

    def test_duplicate_local_labels_for_one_object_are_unresolved(self):
        base = cloud([[i,0,1] for i in range(6)],[12]*6)
        view = cloud([[i,0,1.01] for i in range(6)],[3]*3+[4]*3)
        out,r = fuse_view(base,view,radius=.05,separation=.005)
        self.assertEqual(r["unresolved"],[3,4])
        np.testing.assert_array_equal(out.xyz,base.xyz)

    def test_one_crowded_sample_cannot_establish_instance_identity(self):
        base = cloud([[0,0,1],[1,0,1],[2,0,1]],[12]*3)
        view = cloud([[0,0,z] for z in (1.01,1.011,1.012)],[3]*3)
        _,r = fuse_view(base,view,radius=.05,separation=.005)
        self.assertEqual(r["unresolved"],[3])
        self.assertEqual(r["updated"],0)

    def test_multiple_points_in_one_view_count_as_one_surface_observation(self):
        base = cloud([[0,0,1]],[0])
        view = cloud([[0,0,1.02],[0,0,1.01],[0,0,1.01]],[0,0,0])
        out,r = fuse_view(base,view,radius=.05,separation=.005)
        self.assertEqual(r["updated"],1)
        np.testing.assert_allclose(out.xyz,[[0,0,1.005]])
        np.testing.assert_allclose(out.weights,[2])
        np.testing.assert_allclose(base.xyz,[[0,0,1]])

    def test_model_grid_bridge_labels_only_supported_surface_interiors(self):
        from perception.reconstruction.object_fusion import cloud_from_labeled_geometry
        xyz = np.array([[2,2,1],[5,2,1],[3,2,1],[0,2,1],[2,4,1],[2,5,2]],float)
        depth = np.ones((1,7,8))
        depth[0,5,2] = 2.
        ids = np.full(depth.shape,101)
        ids[:,:,4:] = 102
        a = dict(points=xyz,source_view=np.zeros(len(xyz),dtype=int),depth=depth,
                 world_to_camera=np.eye(3,4)[None],intrinsics=np.eye(3)[None],
                 image_bounds=np.array([[0,0,8,7,8,7]]))
        out = cloud_from_labeled_geometry(a,ids)
        np.testing.assert_array_equal(out.ids,[101,102,-1,-1,-1,-1])
        np.testing.assert_allclose(out.normals[:2],[[0,0,1],[0,0,1]])
        np.testing.assert_array_equal(out.xyz,xyz)
        with self.assertRaises(ValueError):
            cloud_from_labeled_geometry(a,ids[:,:,:-1])

    def test_plane_normal_recovers_a_slanted_patch_and_leaves_boundary_unknown(self):
        from perception.reconstruction.object_fusion import cloud_from_labeled_geometry
        yy,xx=np.indices((19,19))
        k=np.array([[250.,0,9],[0,250.,9],[0,0,1.]])
        rays=np.stack((xx,yy,np.ones_like(xx)),axis=-1) @ np.linalg.inv(k).T
        n=np.array([.6,0,.8])
        depth=1/(rays @ n)
        depth[8,5]+= .001
        xyz=(rays * depth[...,None])[[9,9],[5,9]]
        asset=dict(points=xyz,source_view=np.array([0,0]),depth=depth[None],
                   world_to_camera=np.eye(3,4)[None],intrinsics=k[None],
                   image_bounds=np.array([[0,0,19,19,19,19]]))
        ids=np.full((1,19,19),101)
        ids[:,:,11:]=102
        out=cloud_from_labeled_geometry(asset,ids,normal_method="plane")
        np.testing.assert_array_equal(out.ids,[101,-1])
        self.assertGreater(abs(n @ out.normals[0]),.999)

    def test_separate_identity_does_not_loosen_point_or_boundary_checks(self):
        base = cloud([[i,0,z] for z in (0,.04) for i in range(3)], [11]*3+[12]*3)
        perpendicular = cloud([[i,0,.039] for i in range(3)],[8]*3,(0,1,0))
        ambiguous = cloud([[i,0,.02] for i in range(3)],[8]*3)
        for view, expected in ((perpendicular,{8:12}),(ambiguous,{})):
            out,r=fuse_view(base,view,radius=.05,separation=.005,separate_identity=True)
            self.assertEqual(r["assignments"],expected)
            self.assertEqual(r["updated"],0)
            np.testing.assert_array_equal(out.xyz,base.xyz)

    def test_separate_identity_fuses_only_the_agreeing_points(self):
        base = cloud([[i,0,0] for i in range(4)],[12]*4)
        other = ObjectCloud(base.xyz+[0,0,.01],np.full(4,3),
                            np.array([[0,0,1],[0,1,0],[0,1,0],[0,1,0]]),np.ones(4))
        out,r=fuse_view(base,other,radius=.05,separation=.005,separate_identity=True)
        self.assertEqual(r["assignments"],{3:12})
        self.assertEqual(r["updated"],1)
        np.testing.assert_allclose(out.xyz[:,2],[.005,0,0,0])

    def test_reverse_vote_rejects_small_visible_subset_but_excludes_occluded_points(self):
        base = cloud([[i,0,1] for i in range(6)],[12]*6)
        other = cloud([[i,0,1] for i in range(3)],[7]*3)
        labels=np.array([[7,7,7,-1,-1,-1]])
        depth=np.ones((1,6))
        for hidden, expected in ((False,{}),(True,{7:12})):
            if hidden:
                depth[0,3:]=.5
            _,r=fuse_view(base,other,radius=.05,separation=.005,separate_identity=True,
                          reverse_projection=(np.eye(3,4),np.eye(3),depth,labels))
            self.assertEqual(r["assignments"],expected)

    def test_reverse_vote_requires_distinct_pixels(self):
        base=cloud([[0,0,1],[.01,0,1],[.02,0,1]],[12]*3)
        other=cloud(base.xyz,[7]*3)
        _,r=fuse_view(base,other,radius=.05,separation=.005,separate_identity=True,
                      reverse_projection=(np.eye(3,4),np.eye(3),np.ones((1,1)),np.array([[7]])))
        self.assertEqual(r["assignments"],{})
