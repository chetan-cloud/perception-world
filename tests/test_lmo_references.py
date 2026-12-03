import unittest
import numpy as np

from perception.reconstruction.object_fusion import ObjectCloud
from scripts.lmo_object_fusion import reference_seed


class ReferenceSeedTests(unittest.TestCase):
    def test_reference_seed_preserves_each_label_budget_and_unknowns(self):
        xyz=np.column_stack((np.arange(13),np.zeros((13,2)))).astype(float)
        labels=np.array([-1]+[101]*8+[102]*4)
        normals=np.tile([0.,0.,1.],(len(labels),1))
        a=ObjectCloud(xyz,labels,normals,np.ones(len(labels)))
        refs=(ObjectCloud(xyz+[0,1,0],labels,normals,a.weights),
              ObjectCloud(xyz+[0,2,0],labels,normals,a.weights))
        b,n=reference_seed(a,refs)
        self.assertEqual(n,6)
        np.testing.assert_array_equal(np.sort(b.ids),labels)
        np.testing.assert_array_equal(b.xyz[b.ids<0],a.xyz[a.ids<0])
        self.assertEqual(int((b.xyz[:,1]>0).sum()),6)
