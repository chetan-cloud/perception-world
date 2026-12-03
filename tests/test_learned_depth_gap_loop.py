import numpy as np
from scripts.learned_depth_gap_loop import align_depth, variants


def test_inverse_depth_alignment_fits_scale_offset_without_using_test_cells():
    y,x=np.indices((48,72))
    rel=(x+2*y)/100
    metric=1/(.65*rel+.5)
    inv,scale,valid,diagnostic=align_depth(rel,metric)
    np.testing.assert_allclose(scale/inv,metric,rtol=1e-7)
    assert valid.all()
    assert diagnostic["heldout_anchor_median_inverse_relative_error"]<1e-7


def test_consensus_keeps_only_noncontradictory_geometry_and_captured_colors():
    pts=np.array([[0.,0.,1.],[.3,.3,1.],[.6,.6,1.],[.9,.9,1.]])
    colors=np.array([[10,15,22],[20,21,24],[30,41,54],[42,51,62]],np.uint8)
    delta=np.array([[.01,.01,.01,.02],[.02,.02,.12,.01]])
    anchored=np.array([[True,False,True,True],[False,False,True,True]])
    veto=np.array([False,False,False,True])
    x,c=variants([(pts,colors,delta,anchored,veto)],.04,2,True,1.)
    np.testing.assert_array_equal(x,pts[:1])
    np.testing.assert_array_equal(c,colors[:1])
