import numpy as np

from scripts.mipnerf_cabinet_surface import UNIT, fit_box, reproject


def test_corner_markings_recover_visible_box_from_distinct_cameras():
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    poses[:, :3, 3] = [[-.8,.1,0],[-.2,-.1,0],[.4,.1,0],[.9,0,0]]
    k = np.array([[400.,0.,140.],[0.,400.,120.],[0.,0.,1.]])
    target = np.array([.4,-.7,4.]) + UNIT*np.array([1.,1.1,1.3])
    pixels = np.stack([reproject(target,p,k)[0] for p in poses])
    found, err = fit_box(poses, k, pixels)
    np.testing.assert_allclose(found,target,atol=1e-7)
    assert err.max() < 1e-6
