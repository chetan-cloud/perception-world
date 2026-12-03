import importlib.util
import unittest

import numpy as np

from scripts.whole_rgb_baseline import dense_reconstruct


@unittest.skipUnless(importlib.util.find_spec("cv2"),"OpenCV is required for calibrated RGB stereo")
class WholeRgbTests(unittest.TestCase):
    def test_three_rgb_views_recover_a_textured_plane_without_depth_input(self):
        h,w=60,80
        k=np.array([[72.,0,w/2],[0,72.,h/2],[0,0,1.]])
        yy,xx=np.indices((h,w))
        poses=np.repeat(np.eye(4)[None],3,axis=0)
        poses[:,0,3]=[-.16,0,.16]
        images=[]
        for dx in poses[:,0,3]:
            u,v=(xx-w/2)*1.35/72+dx,(yy-h/2)*1.35/72
            value=np.clip(128+50*np.sin(103*u+48*v)+36*np.sin(75*v-34*u)+
                          25*np.cos(57*u+62*v),0,255).astype(np.uint8)
            images.append(np.repeat(value[...,None],3,axis=-1))
        points,colors,accepted=dense_reconstruct(images,poses,k,(.95,1.75),steps=45)
        self.assertGreater(len(points),100)
        self.assertEqual(len(points),len(colors))
        self.assertLess(float(np.median(abs(points[:,2]-1.35))),.025)
        self.assertGreaterEqual(sum(n>0 for n in accepted),2,accepted)
