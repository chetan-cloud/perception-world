import unittest
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

from perception.reconstruction.object_coverage import assess


def cube_view(camera):
    """Analytic depth and back-projection for a cube seen by a pinhole camera."""
    camera=np.asarray(camera,float)
    target=np.array([0.,0.,2.])
    f=target-camera
    f/=np.linalg.norm(f)
    right=np.cross([0.,1.,0.],f)
    right/=np.linalg.norm(right)
    r=np.array([right,np.cross(f,right),f])
    pose=np.column_stack((r,-r@camera))
    k=np.array([[68.,0,32],[0,68.,32],[0,0,1.]])
    y,x=np.indices((65,65))
    cam_rays=np.stack(((x-32)/68,(y-32)/68,np.ones_like(x)),axis=-1)
    ray=cam_rays @ r
    lo=np.array([-.35,-.35,1.65])
    hi=np.array([.35,.35,2.35])
    parallel=abs(ray)<1e-9
    invalid=(parallel & ((camera<lo)|(camera>hi))).any(axis=-1)
    with np.errstate(divide="ignore",invalid="ignore"):
        low=(lo-camera)/ray
        high=(hi-camera)/ray
    start=np.where(parallel,-np.inf,np.minimum(low,high)).max(axis=-1)
    finish=np.where(parallel,np.inf,np.maximum(low,high)).min(axis=-1)
    visible=(start>0)&(start<finish)&~invalid
    depth=np.zeros(x.shape,float)
    depth[visible]=start[visible]
    xyz=camera+ray[visible]*depth[visible,None]
    return (pose,k,depth,visible.astype(int)),xyz


class ObjectCoverageTests(unittest.TestCase):
    def test_dense_front_face_is_not_multi_angle_coverage(self):
        front,p=cube_view([0,0,0])
        side,q=cube_view([1.8,0,.2])
        ids=np.ones(len(p),int)
        self.assertFalse(assess(p,ids,[front,front])[1]["geometry_sufficient"])
        sparse=assess(p,ids,[front,side])[1]
        self.assertFalse(sparse["geometry_sufficient"])
        self.assertEqual(sparse["views"][1]["state"],"incomplete")
        full=np.concatenate([p,q])
        ok=assess(full,np.ones(len(full),int),[front,side])[1]
        self.assertTrue(ok["geometry_sufficient"])
        self.assertGreater(ok["support_angle_deg"],25)

    def test_occluded_view_does_not_certify_but_missing_depth_is_a_veto(self):
        front,p=cube_view([0,0,0])
        side,q=cube_view([1.8,0,.2])
        xyz=np.concatenate([p,q])
        ids=np.ones(len(xyz),int)
        blank=(*side[:3],np.zeros_like(side[3]))
        self.assertFalse(assess(xyz,ids,[front,blank])[1]["geometry_sufficient"])
        self.assertTrue(assess(xyz,ids,[front,side,blank])[1]["geometry_sufficient"])
        missing=(*side[:2],np.zeros_like(side[2]),side[3])
        self.assertFalse(assess(xyz,ids,[front,side,missing])[1]["geometry_sufficient"])

    def test_wrong_owners_and_duplicate_points_do_not_count(self):
        front,p=cube_view([0,0,0])
        xyz=np.repeat(p,3,axis=0)
        ids=np.tile([1,1,2],len(p))
        r=assess(xyz,ids,[front],radius=0)[1]
        self.assertEqual(r["views"][0]["covered_pixels"],0)
        self.assertFalse(r["geometry_sufficient"])

    def test_coverage_command_produces_viewer_flags_without_changing_id_status(self):
        front,p=cube_view([0,0,0])
        side,q=cube_view([1.8,0,.2])
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            xyz=np.concatenate([p,q])
            cloud, views, old, output=[folder/n for n in ("cloud.npz","views.npz","old.json","new.json")]
            np.savez(cloud,xyz=xyz,ids=np.ones(len(xyz),int))
            np.savez(views,**dict(zip(("world_to_camera","intrinsics","depth","labels"),
                                     [np.stack([f,s]) for f,s in zip(front,side)])))
            old.write_text('{"1":{"confident_identity":true}}')
            call=[sys.executable,"-m","perception.reconstruction.object_coverage",
                  str(cloud),str(views),str(output),"--evidence",str(old)]
            subprocess.run(call,check=True,capture_output=True)
            self.assertEqual(json.loads(output.read_text()),
                             {"1":{"usable_reference":False,"confident_identity":True,
                                   "geometry_sufficient":True}})
