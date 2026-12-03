"""Reproducible CPU smoke test for two similar, partly occluded objects."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from perception.reconstruction.object_fusion import ObjectCloud, fuse_view


def fixture():
    def plane(x,y,z):
        xx, yy = np.meshgrid(x,y)
        return np.column_stack((xx.ravel(),yy.ravel(),np.full(xx.size,z)))

    a = plane(np.linspace(-.10,.10,11),np.linspace(-.10,.10,11),1.)
    b = a + [.12,0,.055]
    wall = plane(np.linspace(-.30,.35,21),np.linspace(-.20,.20,11),1.12)
    pieces = (a,b,wall)
    truth = np.concatenate(pieces)
    ids = np.repeat([101,102,0],[len(p) for p in pieces])
    normals = np.tile([0.,0.,1.],(len(ids),1))
    base = ObjectCloud(truth+[0,0,.008],ids,normals,np.ones(len(ids)))
    views = []
    for shear, noise, local in ((0.,-.002,(2,7)),(-.4,.002,(7,2))):
        u = truth[:,0]+shear*(truth[:,2]-1.)
        # The foreground rectangle hides a portion of the farther object.
        visible = ~((ids == 102) & (u>=-.10-1e-10) & (u<=.10+1e-10))
        # Exclude the wall area occluded by either rectangle.
        covered = ((u>=-.10-1e-10) & (u<=.10+1e-10)) | (
            (u>=.02+shear*.055-1e-10) & (u<=.22+shear*.055+1e-10))
        visible &= ~((ids == 0) & covered & (np.abs(truth[:,1])<=.10+1e-10))
        view_ids = np.select([ids==101,ids==102],local,default=0)
        views.append(ObjectCloud(truth[visible]+[0,0,noise],view_ids[visible],
                                 normals[visible],np.full(visible.sum(),2.)))
    return base, truth, views


def run():
    base, truth, views = fixture()
    cloud = base
    steps = []
    for view in views:
        cloud, report = fuse_view(cloud,view,radius=.025,separation=.006)
        steps.append(report)
    if [r["assignments"] for r in steps] != [{2:101,7:102},{2:102,7:101}]:
        raise ValueError("Instance identity did not survive the partial observations")
    with TemporaryDirectory() as root:
        path = Path(root)/"scene.npz"
        cloud.save(path)
        restored = ObjectCloud.load(path)
        for key in ("xyz","normals","ids","weights"):
            np.testing.assert_array_equal(getattr(restored,key),getattr(cloud,key))
        counts = {str(i):len(restored.select(i).xyz) for i in (0,101,102)}
    np.testing.assert_array_equal(cloud.ids,base.ids)

    def errors(c):
        dz = abs(c.xyz[:,2]-truth[:,2])*1000
        groups = {str(i):float(dz[base.ids==i].mean()) for i in (0,101,102)}
        return dict(all=float(dz.mean()),**groups)

    control, fused = errors(base), errors(cloud)
    if not (fused["all"] < control["all"] and fused["101"] < control["101"]
            and fused["102"] < control["102"]):
        raise ValueError("Fusion did not reduce the distance to the reference surfaces")
    return dict(point_count=len(cloud.xyz), stored_counts=counts, steps=steps,
                mean_depth_error_mm=dict(unchanged=control,fused=fused))


if __name__ == "__main__":
    print(json.dumps(run(),indent=2))
