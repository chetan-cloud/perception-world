import unittest
import numpy as np

from perception.reconstruction.appearance import propose, signatures
from perception.reconstruction.object_fusion import ObjectCloud, fuse_view


class AppearanceTests(unittest.TestCase):
    def test_muted_light_does_not_break_color_proposal_and_ties_abstain(self):
        ids=np.repeat([1,2],15)[None,:].repeat(20,axis=0)
        rgb=np.zeros((20,30,3),np.uint8)
        rgb[ids==1]=[180,40,20]
        rgb[ids==2]=[20,50,180]
        ref=signatures(rgb,ids)
        query=signatures(rgb//2,ids+10)
        self.assertEqual(propose(query,[ref]),{11:1,12:2})
        self.assertEqual(propose({11:ref[1]},[{1:ref[1],2:ref[1]}]),{})

    def test_appearance_hint_cannot_bypass_geometry_or_surface_direction(self):
        n=np.tile([0.,0.,1.],(3,1))
        base=ObjectCloud(np.array([[i,0,1] for i in range(3)],float),
                         np.array([12]*3),n,np.ones(3))
        other=ObjectCloud(base.xyz.copy(),np.array([7]*3),n,np.ones(3))
        args=dict(radius=.025,separation=.006,appearance_hints={7:12})
        with self.assertRaises(ValueError):
            fuse_view(base,other,**args)
        geometry=np.ones((1,3))
        for d,expected in ((geometry,{7:12}),(.5*geometry,{})):
            _,r=fuse_view(base,other,**args,reverse_projection=(np.eye(3,4),np.eye(3),
                                                               d,np.full((1,3),7)))
            self.assertEqual(r["assignments"],expected)
        different=ObjectCloud(other.xyz,other.ids,n[:,[0,2,1]],other.weights)
        _,r=fuse_view(base,different,**args,
                      reverse_projection=(np.eye(3,4),np.eye(3),geometry,np.full((1,3),7)))
        self.assertEqual(r["assignments"],{})
        self.assertEqual(r["updated"],0)
