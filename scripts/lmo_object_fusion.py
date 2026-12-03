"""Experimental BOP LM-O measured-depth, supplied-mask occlusion replay."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from perception.reconstruction.appearance import propose, signatures
from perception.reconstruction.benchmark import camera_points, compare_depth, render_depth
from perception.reconstruction.object_fusion import ObjectCloud, cloud_from_labeled_geometry, fuse_view

SCENE = "test/000002"
# Chosen using pose proximity and visibility metadata before depth scoring.
INPUTS = (58,474,415)
HOLDOUTS = (61,438)
ANCHOR_OBJECT = 5
# Disjoint from the known failure group. Chosen using alignment pose distance,
# rotation similarity and partial visibility of object 10, not depth scores.
OTHER_INPUTS = (126,203,402)
OTHER_HOLDOUTS = (549,691)
REFERENCES = (473,540)
OTHER_REFERENCES = (535,453)


def reference_seed(seed, references):
    """Replace at most one quarter per reference and object, holding counts fixed."""
    rng=np.random.default_rng(11)
    keep=np.ones(len(seed.ids),bool)
    parts=[]
    for ident in np.unique(seed.ids[seed.ids>0]):
        ids=np.flatnonzero(seed.ids==ident)
        n=0
        for ref in references:
            chosen=np.flatnonzero(ref.ids==ident)
            if len(chosen):
                chosen=rng.choice(chosen,min(len(chosen),len(ids)//4),replace=False)
                parts.append((ref,chosen))
                n+=len(chosen)
        keep[rng.choice(ids,n,replace=False)]=False
    parts.insert(0,(seed,keep))
    merged=ObjectCloud(*(np.concatenate([getattr(c,k)[m] for c,m in parts])
                         for k in ("xyz","ids","normals","weights")))
    np.testing.assert_array_equal(np.sort(merged.ids),np.sort(seed.ids))
    return merged,int((~keep).sum())


def replay(archive, *, other=False, multi_reference=False, appearance=False):
    inputs,holdouts=(OTHER_INPUTS,OTHER_HOLDOUTS) if other else (INPUTS,HOLDOUTS)
    refs=(OTHER_REFERENCES if other else REFERENCES) if multi_reference else ()
    def read_json(z,name):
        return json.loads(z.read(f"{SCENE}/{name}.json"))

    def image(z,name):
        with Image.open(BytesIO(z.read(f"{SCENE}/{name}.png"))) as im:
            return np.asarray(im)

    raw,annotated,rgbs=[],[],[]
    with ZipFile(archive) as z:
        cams, poses, info = (read_json(z,n) for n in ("scene_camera","scene_gt","scene_gt_info"))
        for frame in inputs+refs+holdouts:
            k = np.asarray(cams[str(frame)]["cam_K"]).reshape(3,3)
            gt = poses[str(frame)]
            anchors = [g for g in gt if g["obj_id"]==ANCHOR_OBJECT]
            if len(anchors)!=1:
                raise ValueError("Need exactly one static alignment anchor per frame")
            g=anchors[0]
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
            if frame in inputs+refs:
                if appearance:
                    rgbs.append(image(z,f"rgb/{frame:06d}")[...,:3])
                masks = [(g["obj_id"],image(z,f"mask_visib/{frame:06d}_{j:06d}")>0)
                         for j,g in enumerate(gt)]
                if len({i for i,_ in masks})!=len(masks):
                    raise ValueError("Fixture expects one instance per object category")
                annotated.append((masks,{str(g["obj_id"]):t["visib_fract"]
                                          for g,t in zip(gt,info[str(frame)])}))

    clouds, expected, projections, appearances=[], [], [], []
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
        gt_ids={obj if v==0 or v>=len(inputs) else 100*v+(19-obj):obj for obj,_ in masks}
        inverse={value:key for key,value in gt_ids.items()}
        for obj,mask in masks:
            labels[mask & ~overlap]=inverse[obj]
        clouds.append(cloud_from_labeled_geometry(data,labels[None],normal_method="plane"))
        projections.append((data["world_to_camera"][0],k,depth,labels))
        if appearance:
            appearances.append(signatures(rgbs[v],labels))
        expected.append(gt_ids)
    seed=clouds[0]
    views=clouds[1:len(inputs)]
    nsrc=len(inputs)+len(refs)
    truth=np.stack([d for d,*_ in raw[nsrc:]])
    held=raw[nsrc:]
    candidate={}

    if refs:
        multi,replaced=reference_seed(seed,clouds[len(inputs):])
    else:
        multi,replaced=seed,0
    rules=("joint","separate","reciprocal")+ (("multi_reciprocal",) if refs else ())
    if appearance:
        rules+=("appearance_reciprocal",)
        references=[appearances[0],*appearances[len(inputs):]]
    for rule in rules:
        original=multi if rule in ("multi_reciprocal","appearance_reciprocal") else seed
        updated=original
        rows=[]
        for j,(v,ref,project) in enumerate(zip(views,expected[1:],projections[1:]),1):
            old=updated
            hints=propose(appearances[j],references) if rule=="appearance_reciprocal" else None
            updated,report=fuse_view(old,v,radius=.025,separation=.006,
                                     separate_identity=(rule!="joint"),
                                     reverse_projection=project if "reciprocal" in rule else None,
                                     appearance_hints=hints)
            np.testing.assert_array_equal(original.ids,updated.ids)
            np.testing.assert_array_equal(old.xyz[old.ids<0],updated.xyz[old.ids<0])
            mapping=report["assignments"]
            if hints is not None:
                report["appearance_proposals"]=hints
                report["proposal_correct"]=sum(ref[x]==y for x,y in hints.items())
                report["proposal_wrong"]=sum(ref[x]!=y for x,y in hints.items())
            incorrect=[x for x,y in mapping.items() if ref[x]!=y]
            rows.append(dict(**report,
                             correct=sum(ref[x]==y for x,y in mapping.items()),
                             correct_non_anchor=sum(ref[x]==y and y!=ANCHOR_OBJECT
                                                    for x,y in mapping.items()),
                             wrong=len(incorrect),
                             wrong_updates=sum(report.get("updated_by_view_label",{}).get(x,0)
                                               for x in incorrect) if rule!="joint" else None))
        depths={}
        for label, keep in [("all",np.ones(len(original.ids),bool)),
                            *((str(j),original.ids==j) for j in (8,10))]:
            if not keep.any():
                continue
            before,after=(np.stack([render_depth(cloud.xyz[keep],p,k,d.shape)
                                    for d,p,k,*_ in held]) for cloud in (original,updated))
            depths[label]=compare_depth(before,after,truth)
        candidate[rule]=dict(updates=rows,heldout=depths)
    return dict(inputs=inputs,holdouts=holdouts,anchor=ANCHOR_OBJECT,
                point_count=len(seed.ids),reference_frames=refs,replaced_points=replaced,
                visibility=[r[1] for r in annotated],
                labeled_counts=[{str(k):int(np.sum(c.ids==k)) for k in e}
                                for c,e in zip(clouds,expected)],rules=candidate)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--other",action="store_true",help="Use the disjoint validation view group")
    p.add_argument("--multi-reference",action="store_true",
                   help="Compare manually associated reference views at equal point counts")
    p.add_argument("--appearance",action="store_true",help="Test masked color proposals under a geometry veto")
    a=p.parse_args()
    print(json.dumps(replay(a.archive,other=a.other,multi_reference=a.multi_reference,
                            appearance=a.appearance),indent=2))
