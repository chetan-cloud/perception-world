import numpy as np
from scripts.room_view_conditioned_color import appearance


def test_closest_color_uses_real_visibility_and_falls_back():
    p=np.zeros((3,3))
    old=np.array([[20,30,40],[25,35,45],[50,60,70]],np.uint8)
    atlas=np.array([[[100,0,0],[110,0,0],[120,0,0]],
                    [[0,100,0],[0,110,0],[0,120,0]]],np.uint8)
    seen=np.array([[1,0,0],[1,1,0]],bool)
    cam=np.array([[0.,0.,0.],[2.,0.,0.]])
    a=appearance(p,old,atlas,seen,cam,np.array([.1,0.,0.]),neighbors=1)
    np.testing.assert_array_equal(a,np.array([[100,0,0],[0,110,0],[50,60,70]],np.uint8))
