import numpy as np
from scripts.mipnerf_shadow_ablation import add_only_dark


def test_selective_pass_only_adds_dark_uncovered_samples():
    # Dark surface, two separate but overlapping real-camera analogues.
    poses=np.repeat(np.eye(4)[None],2,axis=0)
    poses[1,0,3]=.03
    k=np.array([[20.,0.,12.],[0.,20.,12.],[0.,0.,1.]])
    view=np.full((25,25,3),20,dtype=np.uint8)
    original=np.array([[0.,0.,3.]])
    candidate=np.array([[0.,0.,2.], [.6,0.,2.], [-.6,0.,2.]])
    color=np.array([[20,20,20],[20,20,20],[180,180,180]],dtype=np.uint8)
    selected,rgb=add_only_dark(original,candidate,color,[view,view],poses,k)
    np.testing.assert_array_equal(selected,candidate[[1]])
    np.testing.assert_array_equal(rgb,color[[1]])
