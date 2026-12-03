import unittest

import numpy as np

from perception.reconstruction.object_next_view import rank_angles


def camera(x,y,z):
    origin=np.array([x,y,z],float)
    axis=np.array([0.,0.,2.])-origin
    axis/=np.linalg.norm(axis)
    side=np.cross([0,1,0],axis)
    side/=np.linalg.norm(side)
    rot=np.array([side,np.cross(axis,side),axis])
    return np.column_stack((rot,-rot@origin))


class ObjectNextViewTests(unittest.TestCase):
    def setUp(self):
        yy,xx=np.mgrid[-.3:.31:.03,-.3:.31:.03]
        self.xyz=np.column_stack((xx.ravel(),yy.ravel(),np.full(xx.size,2.)))
        self.ids=np.ones(len(self.xyz),int)
        self.n=np.tile([0,0,1],(len(self.xyz),1))
        self.k=np.array([[110.,0,48],[0,110.,48],[0,0,1]])
        self.metadata=[(camera(x,0,z),self.k,(96,96)) for x,z in ((0,0),(1.,.3),(0,4))]

    def test_side_angle_wins_over_duplicate_and_unsupported_back_view(self):
        a=rank_angles(self.xyz,self.ids,self.n,1,[[0,0,0]],self.metadata)
        self.assertAlmostEqual(a[0]["score"],0.)
        self.assertGreater(a[1]["score"],0.)
        self.assertEqual(a[2]["score"],0.)
        self.assertEqual(a[2]["visible_points"],0)

    def test_known_foreground_occluder_does_not_count_as_target_support(self):
        origin=np.array([1.,0.,.3])
        blocker=origin+.7*(self.xyz-origin)
        n=len(blocker)
        a=rank_angles(np.concatenate((self.xyz,blocker)),
                      np.concatenate((self.ids,np.zeros(n,int))),
                      np.concatenate((self.n,self.n)),1,[[0,0,0]],self.metadata)
        self.assertEqual(a[1]["visible_points"],0)
        self.assertEqual(a[1]["score"],0.)
