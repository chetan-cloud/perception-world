import unittest

import numpy as np

from perception.reconstruction.uncertain_preview import PreviewEvidence, blur_uncertain_objects


class UncertainPreviewTests(unittest.TestCase):
    def test_both_identity_evidence_and_geometry_are_needed_to_stay_sharp(self):
        grid=np.repeat([1,2,3,4,5,0,-1],12)[None,:].repeat(20,axis=0)
        y,x=np.indices(grid.shape)
        rgb=np.repeat(((x+y)%2*255).astype(np.uint8)[...,None],3,axis=-1)
        original=rgb.copy()
        out,changed=blur_uncertain_objects(rgb,grid,{
            1:PreviewEvidence(False,False,True),
            2:PreviewEvidence(True,False,True),
            3:PreviewEvidence(False,True,True),
            5:PreviewEvidence(True,True,False),
        },radius=3)
        self.assertEqual(changed,{1:240,4:240,5:240})
        np.testing.assert_array_equal(out[~np.isin(grid,[1,4,5])],
                                      original[~np.isin(grid,[1,4,5])])
        self.assertLess(out[grid==1].std(),20)
        np.testing.assert_array_equal(rgb,original)

    def test_adjacent_color_does_not_bleed_into_unknown_object(self):
        rgb=np.zeros((24,24,3),np.uint8)
        rgb[:,:12,0]=255
        rgb[:,12:,2]=255
        ids=np.zeros((24,24),int)
        ids[:,:12]=9
        out,_=blur_uncertain_objects(rgb,ids,radius=5)
        np.testing.assert_array_equal(out,rgb)

    def test_bad_evidence_and_mismatched_mask_rejected(self):
        rgb=np.zeros((3,4,3),np.uint8)
        with self.assertRaises(ValueError):
            blur_uncertain_objects(rgb,np.zeros((4,3),int))
        with self.assertRaises(ValueError):
            blur_uncertain_objects(rgb,np.ones((3,4),int),{1:False})
        with self.assertRaises(ValueError):
            PreviewEvidence("false",False)
