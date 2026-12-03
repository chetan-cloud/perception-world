"""Labeled TUM cabinet smoke test: measured depth/poses, no inference."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from perception.reconstruction.benchmark import TUM_FR3_K, camera_points, compare_depth, render_depth
from perception.reconstruction.object_fusion import (
    _nearest_distinct, cloud_from_labeled_geometry, fuse_view,
)

# Manually marked input RGB interiors at half resolution, before scoring.
FRAME_IDS = [30,36,42,33,39,45]
CABINET = (
    ((103,36),(169,22),(275,81),(247,167),(184,205),(116,115)),
    ((102,39),(170,24),(281,84),(251,168),(188,210),(116,116)),
    ((104,39),(169,25),(283,85),(251,171),(188,210),(115,118)),
)
FLOOR = (
    ((15,90),(75,75),(88,122),(139,195),(102,224),(15,219)),
    ((290,110),(315,100),(315,229),(255,224),(250,189),(266,181)),
)


def label_grid(i):
    out = Image.new("I", (640,480), -1)
    draw = ImageDraw.Draw(out)
    for poly in FLOOR:
        draw.polygon([(2*x,2*y) for x,y in poly],fill=0)
    draw.polygon([(2*x,2*y) for x,y in CABINET[i]],fill=(101,2,7)[i])
    return np.asarray(out)[None]


def depth_cloud(depth, pose, i, *, stride=4, normal_method="cross", labels=label_grid):
    y,x = np.mgrid[:depth.shape[0]:stride,:depth.shape[1]:stride]
    ok = np.isfinite(depth[y,x]) & (depth[y,x]>0)
    q = camera_points(x[ok],y[ok],depth[y[ok],x[ok]],TUM_FR3_K)
    rot,t = pose[:3,:3],pose[:3,3]
    h,w = depth.shape
    world = q @ rot.T+t
    w2c = np.column_stack((rot.T,-rot.T@t))
    asset = dict(points=world,source_view=np.zeros(len(world),int),depth=depth[None],
                 world_to_camera=w2c[None],intrinsics=TUM_FR3_K[None],
                 image_bounds=np.array([[0,0,w,h,w,h]]))
    return cloud_from_labeled_geometry(asset,labels(i),normal_method=normal_method)


def replay(root, *, normal_method="cross", labels=label_grid, frame_ids=FRAME_IDS,
           objects=None, separate_identity=False):
    objects = {"labeled_cabinet":101,"labeled_floor":0} if objects is None else objects
    tracked = set(objects.values())
    frames = json.loads((root/"frames.json").read_text())["frames"]
    if ([f["rgb_index"] for f in frames] != frame_ids
            or [f["role"] for f in frames] != ["input"]*3+["heldout"]*3):
        raise ValueError("Masks require the exact six RGB-D fixture frames")
    with np.load(root/"measured.npz",allow_pickle=False) as f:
        inputs,poses,truth,tests=(f[k] for k in ("input_depth_m","input_c2w",
                                               "heldout_depth_m","heldout_c2w"))
    seed, *views = [depth_cloud(d,p,i,normal_method=normal_method,labels=labels)
                    for i,(d,p) in enumerate(zip(inputs,poses))]
    cloud = seed
    diagnostics = []
    for v in views:
        if tracked == {0,101}:
            idx,d,rival = _nearest_distinct(cloud,v)
            obj = v.ids>0
            close = obj & (idx>=0) & (d<=.025) & (cloud.ids[idx]==101)
            separated = close & (rival>d+.006)
            agreement = np.abs(np.einsum("ij,ij->i",v.normals,cloud.normals[idx]))>=.95
        old_weights=cloud.weights
        cloud,info=fuse_view(cloud,v,radius=.025,separation=.006,
                            separate_identity=separate_identity)
        np.testing.assert_array_equal(cloud.ids,seed.ids)
        np.testing.assert_array_equal(cloud.xyz[cloud.ids<0],seed.xyz[seed.ids<0])
        updated=cloud.weights>old_weights
        info["updated_by_id"]={str(k):int(sum(updated & (cloud.ids==k))) for k in sorted(tracked)}
        if tracked == {0,101}:
            info["cabinet_support"] = dict(labeled=int(obj.sum()),near_anchor=int(close.sum()),
                                           separated=int(separated.sum()),
                                           normal_agreement=int((separated & agreement).sum()))
        diagnostics.append(info)
    by_scope={}
    for name, keep in [("full_cloud",np.ones(len(seed.ids),bool)),
                       *((label,seed.ids==k) for label,k in objects.items())]:
        base,updated=seed.xyz[keep],cloud.xyz[keep]
        depth_a=np.stack([render_depth(base,p,TUM_FR3_K,z.shape) for p,z in zip(tests,truth)])
        depth_b=np.stack([render_depth(updated,p,TUM_FR3_K,z.shape) for p,z in zip(tests,truth)])
        # Comparison uses the identical measured pixels both clouds reach.
        by_scope[name]=compare_depth(depth_a,depth_b,truth)
    counts={str(k):int(sum(seed.ids==k)) for k in sorted({-1} | tracked)}
    return dict(frame_ids=frame_ids,point_count=len(seed.xyz),point_counts_by_id=counts,
                updates=diagnostics,heldouts=by_scope)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture",type=Path)
    parser.add_argument("--normal-method",choices=("cross","plane"),default="cross")
    parser.add_argument("--separate-identity",action="store_true")
    args=parser.parse_args()
    print(json.dumps(replay(args.fixture,normal_method=args.normal_method,
                            separate_identity=args.separate_identity),indent=2))
