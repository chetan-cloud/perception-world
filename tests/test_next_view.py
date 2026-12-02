import unittest

import numpy as np

from perception.reconstruction.next_view import diversity_multiplier, pose_scores


class NextViewTests(unittest.TestCase):
    def test_overlap_beats_empty_space(self):
        k=np.array([[40.,0,32],[0,40.,32],[0,0,1.]])
        x,y=np.meshgrid(np.linspace(-.7,.7,30),np.linspace(-.7,.7,30))
        pts=np.c_[x.ravel(),y.ravel(),np.full(x.size,2.)]
        p=np.repeat(np.eye(4)[None],2,axis=0)
        p[1,0,3]=100
        s=pose_scores(pts,p,np.eye(4),k,(64,64),tile=8)
        self.assertGreater(s[0,0],s[1,0])
        self.assertEqual(s[1,0],-1.)
        np.testing.assert_allclose(s,pose_scores(pts,p,np.eye(4),k,(64,64),tile=8))


    def test_penalizes_redundancy_and_retains_large_pose_changes(self):
        before = np.eye(4)[None]
        choices = np.repeat(before, 3, axis=0)
        choices[1,0,3] = .3
        choices[2,:3,:3] = [[0,0,1],[0,1,0],[-1,0,0]]
        np.testing.assert_allclose(diversity_multiplier(choices,before), [.15,1,1])
        np.testing.assert_allclose(diversity_multiplier(choices,[]), [1,1,1])
