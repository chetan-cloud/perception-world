import unittest
import numpy as np

from scripts.lmo_capture_steps import matched_additions


class CaptureStepTests(unittest.TestCase):
    def test_same_budget_and_no_midpoint_points_in_end_additions(self):
        def row(xs):
            return np.column_stack((xs,np.zeros((len(xs),2))))
        seed=row([0,1])
        bridge=row([2,3,4,5])
        final=row([4,5,6,7,8,9])
        jump,mid,end=matched_additions(seed,bridge,final,cap=5)
        self.assertEqual(len(jump),4)
        self.assertEqual(len(mid),2)
        self.assertEqual(len(end),2)
        self.assertFalse(set(mid[:,0])&set(end[:,0]))
        self.assertTrue((end[:,0]>=6).all())
        for a,b in zip((jump,mid,end),matched_additions(seed,bridge,final,cap=5)):
            np.testing.assert_array_equal(a,b)

    def test_empty_bridge_has_no_matched_comparison_budget(self):
        seed=np.zeros((2,3))
        out=matched_additions(seed,np.empty((0,3)),np.ones((4,3)))
        self.assertTrue(all(len(x)==0 for x in out))
