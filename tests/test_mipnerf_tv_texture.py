import numpy as np

from scripts.mipnerf_cabinet_surface import reproject
from scripts.mipnerf_tv_texture import fit_plane, grid_triangles


def test_tv_plane_recovers_geometry_from_orthogonal_bezel_lines():
    poses=np.repeat(np.eye(4)[None],4,axis=0)
    poses[:,:3,3]=[[-1.,.15,0.],[-.4,-.3,0.],[.5,.1,.1],[1.,.2,-.1]]
    k=np.array([[400.,0.,320.],[0.,400.,220.],[0.,0.,1.]])
    a=np.array([.3,.1,5.])
    up=np.array([0.,-1.,0.])
    right=np.array([1.,0.,0.])
    edges=np.stack([np.stack([reproject(np.stack((a,a+v)),cam,k)[0]
                               for v in (up,right)]) for cam in poses])
    corner,axes,err=fit_plane(poses,k,edges)
    np.testing.assert_allclose(corner,a,atol=1e-7)
    np.testing.assert_allclose(axes,np.column_stack((right,up)),atol=1e-7)
    assert np.max(err)<1e-6


def test_tv_mesh_does_not_bridge_a_missing_photo_region():
    ids=np.array([[0,1,-1],[2,3,-1],[-1,-1,4]])
    np.testing.assert_array_equal(grid_triangles(ids),[[0,1,2],[1,3,2]])
