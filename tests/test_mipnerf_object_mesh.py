import numpy as np
from scripts.mipnerf_object_mesh import tessellate
from scipy.spatial import Delaunay


def test_faces_do_not_span_a_hole_in_an_instance():
    valid = np.ones((61,61),bool)
    valid[22:39,22:39]=False
    dep=np.full_like(valid,2.,dtype=float)
    uv,faces=tessellate(valid,dep)
    assert len(faces)>0
    excluded=(uv[faces].mean(1)[:,0]>=22)&(uv[faces].mean(1)[:,0]<39)&(uv[faces].mean(1)[:,1]>=22)&(uv[faces].mean(1)[:,1]<39)
    assert not excluded.any()
    assert valid[uv[faces,1],uv[faces,0]].all()


def test_faces_do_not_bridge_depth_discontinuity_inside_one_mask():
    mask=np.ones((61,61),bool)
    dep=np.full((61,61),2.)
    dep[:,31:]=3.5
    uv,faces=tessellate(mask,dep)
    assert len(faces)>0
    consistent=dep[uv[faces,1],uv[faces,0]]
    assert np.ptp(consistent,axis=1).max()==0
