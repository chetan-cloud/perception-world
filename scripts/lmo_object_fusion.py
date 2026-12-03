"""Experimental BOP LM-O measured-depth, supplied-mask occlusion replay."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from perception.reconstruction.benchmark import camera_points, compare_depth, render_depth
from perception.reconstruction.object_fusion import cloud_from_labeled_geometry, fuse_view

SCENE = "test/000002"
# Chosen using pose proximity and visibility metadata before depth scoring.
INPUTS = (58,474,415)
HOLDOUTS = (61,438)
ANCHOR_OBJECT = 5
# Disjoint from the known failure group. Chosen using alignment pose distance,
# rotation similarity and partial visibility of object 10, not depth scores.
OTHER_INPUTS = (126,203,402)
OTHER_HOLDOUTS = (549,691)


def replay(archive, *, other=False):
    inputs,holdouts=(OTHER_INPUTS,OTHER_HOLDOUTS) if other else (INPUTS,HOLDOUTS)
    def read_json(z,name):
        return json.loads(z.read(f"{SCENE}/{name}.json"))

    def image(z,name):
        with Image.open(BytesIO(z.read(f"{SCENE}/{name}.png"))) as im:
            return np.asarray(im)

    raw,annotated=[],[]
    with ZipFile(archive) as z:
        cams, poses, info = (read_json(z,n) for n in ("scene_camera","scene_gt","scene_gt_info"))
        for frame in inputs+holdouts:
            k = np.asarray(cams[str(frame)]["cam_K"]).reshape(3,3)
            gt = poses[str(frame)]
            refs = [g for g in gt if g["obj_id"]==ANCHOR_OBJECT]
            if len(refs)!=1:
                raise ValueError("Need exactly one static alignment anchor per frame")
            g=refs[0]
            rot = np.asarray(g["cam_R_m2c"]).reshape(3,3)
            # Some supplied rotations differ slightly from a unit rotation.
            # Project to SO(3) before transpose-as-inverse and normal transport.
            u,_,vt=np.linalg.svd(rot)
            if np.linalg.det(u@vt)<=0 or np.max(abs(rot@rot.T-np.eye(3)))>.005:
                raise ValueError("Invalid benchmark rotation")
            rot=u@vt
            t = np.asarray(g["cam_t_m2c"])/1000
            c2w = np.eye(4)
            c2w[:3,:3],c2w[:3,3] = rot.T,-rot.T@t
            depth = image(z,f"depth/{frame:06d}").astype(float)*cams[str(frame)]["depth_scale"]/1000
            raw.append((depth,c2w,k,rot,t))
            if frame in inputs:
                masks = [(g["obj_id"],image(z,f"mask_visib/{frame:06d}_{j:06d}")>0)
                         for j,g in enumerate(gt)]
                if len({i for i,_ in masks})!=len(masks):
                    raise ValueError("Fixture expects one instance per object category")
                annotated.append((masks,{str(g["obj_id"]):t["visib_fract"]
                                          for g,t in zip(gt,info[str(frame)])}))

    clouds, expected, projections=[], [], []
    for v,((depth,c2w,k,rot,t),(masks,_)) in enumerate(zip(raw,annotated)):
        h,w=depth.shape
        y,x=np.mgrid[0:h:3,0:w:3]
        ok=depth[y,x]>0
        xyz=(camera_points(x[ok],y[ok],depth[y[ok],x[ok]],k)-t)@rot
        data=dict(points=xyz,source_view=np.zeros(len(xyz),int),depth=depth[None],
                  world_to_camera=np.column_stack((rot,t))[None],intrinsics=k[None],
                  image_bounds=np.array([[0,0,w,h,w,h]]))
        # Unknown includes unannotated objects and background; mask overlap is unknown.
        labels=np.full((h,w),-1)
        overlap=np.sum([m for _,m in masks],axis=0)>1
        gt_ids={obj if v==0 else 100*v+(19-obj):obj for obj,_ in masks}
        inverse={value:key for key,value in gt_ids.items()}
        for obj,mask in masks:
            labels[mask & ~overlap]=inverse[obj]
        clouds.append(cloud_from_labeled_geometry(data,labels[None],normal_method="plane"))
        projections.append((data["world_to_camera"][0],k,depth,labels))
        expected.append(gt_ids)
    seed,*views=clouds
    truth=np.stack([d for d,*_ in raw[len(inputs):]])
    held=raw[len(inputs):]
    candidate={}

    for rule in ("joint","separate","reciprocal"):
        updated=seed
        rows=[]
        for v,ref,project in zip(views,expected[1:],projections[1:]):
            old=updated
            updated,report=fuse_view(old,v,radius=.025,separation=.006,
                                     separate_identity=(rule!="joint"),
                                     reverse_projection=project if rule=="reciprocal" else None)
            np.testing.assert_array_equal(seed.ids,updated.ids)
            np.testing.assert_array_equal(old.xyz[old.ids<0],updated.xyz[old.ids<0])
            mapping=report["assignments"]
            incorrect=[x for x,y in mapping.items() if ref[x]!=y]
            rows.append(dict(**report,
                             correct=sum(ref[x]==y for x,y in mapping.items()),
                             correct_non_anchor=sum(ref[x]==y and y!=ANCHOR_OBJECT
                                                    for x,y in mapping.items()),
                             wrong=len(incorrect),
                             wrong_updates=sum(report.get("updated_by_view_label",{}).get(x,0)
                                               for x in incorrect) if rule!="joint" else None))
        depths={}
        for label, keep in [("all",np.ones(len(seed.ids),bool)),
                            *((str(j),seed.ids==j) for j in (8,10))]:
            if not keep.any():
                continue
            before,after=(np.stack([render_depth(cloud.xyz[keep],p,k,d.shape)
                                    for d,p,k,*_ in held]) for cloud in (seed,updated))
            depths[label]=compare_depth(before,after,truth)
        candidate[rule]=dict(updates=rows,heldout=depths)
    return dict(inputs=inputs,holdouts=holdouts,anchor=ANCHOR_OBJECT,
                point_count=len(seed.ids), visibility=[r[1] for r in annotated],
                labeled_counts=[{str(k):int(np.sum(c.ids==k)) for k in e}
                                for c,e in zip(clouds,expected)],rules=candidate)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--other",action="store_true",help="Use the disjoint validation view group")
    a=p.parse_args()
    print(json.dumps(replay(a.archive,other=a.other),indent=2))
