"""Measured-depth comparison: one camera jump versus two smaller moves."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from perception.reconstruction.benchmark import camera_points
from perception.reconstruction.object_coverage import _project
from scripts.lmo_object_fusion import ANCHOR_OBJECT, SCENE

# Fixed from camera poses before accessing candidate masks or depth scores.
PATHS=((58,415,47,(61,438)),(126,589,652,(549,691)))
TARGETS=(8,10)
DRAWS=(11,29,47)


def novel(existing, candidates, minimum=.007):
    if not len(existing):
        return candidates
    return candidates[cKDTree(existing).query(candidates)[0]>=minimum]


def matched_additions(seed,mid,end,*,draw=11,cap=300):
    """Exact matched total, splitting bridge samples equally across its moves."""
    if type(cap) is not int or cap<0:
        raise ValueError("Expected a nonnegative integer point cap")
    m=novel(seed,mid)
    e=novel(seed,end)
    e2=novel(mid,e)
    half=min(cap//2,len(m),len(e)//2,len(e2))
    rng=np.random.default_rng(draw)

    def sample(x,n):
        return x[np.sort(rng.choice(len(x),n,replace=False))]
    return sample(e,2*half),sample(m,half),sample(e2,half)


def replay(archive, *, export=None):
    rows=[]
    with ZipFile(archive) as z:
        def image(path):
            with Image.open(BytesIO(z.read(f"{SCENE}/{path}.png"))) as im:
                return np.asarray(im)

        cams,gt=(json.loads(z.read(f"{SCENE}/{p}.json"))
                 for p in ("scene_camera","scene_gt"))
        poses={}
        fields={}
        for frame in {p for s,m,e,hs in PATHS for p in (s,m,e,*hs)}:
            g=gt[str(frame)]
            anchor,=[a for a in g if a["obj_id"]==ANCHOR_OBJECT]
            r=np.asarray(anchor["cam_R_m2c"]).reshape(3,3)
            u,_,vt=np.linalg.svd(r)
            if np.linalg.det(u@vt)<=0 or np.max(abs(r@r.T-np.eye(3)))>.005:
                raise ValueError("Invalid benchmark rotation")
            r=u@vt
            t=np.asarray(anchor["cam_t_m2c"])/1000
            pose=np.column_stack((r,t))
            k=np.asarray(cams[str(frame)]["cam_K"]).reshape(3,3)
            d=image(f"depth/{frame:06d}").astype(float)*cams[str(frame)]["depth_scale"]/1000
            poses[frame]=(pose,k,-r.T@t)
            masks={}
            for i,a in enumerate(g):
                if a["obj_id"] in TARGETS:
                    masks[a["obj_id"]]=image(f"mask_visib/{frame:06d}_{i:06d}")>0
            if not all(mask.shape==d.shape for mask in masks.values()):
                raise ValueError("Mismatched depth and masks")
            fields[frame]=(d,masks)

    def observed(frame,object_id,stride=1):
        d,masks=fields[frame]
        pose,k,_=poses[frame]
        m=masks.get(object_id,np.zeros(d.shape,bool))
        if not object_id:
            m=np.ones(d.shape,bool)
            for instance in masks.values():
                m &= ~instance
        y,x=np.mgrid[0:d.shape[0]:stride,0:d.shape[1]:stride]
        valid=np.isfinite(d[y,x])&(d[y,x]>0)
        take=valid & m[y,x]
        y,x=y[take],x[take]
        return (camera_points(x,y,d[y,x],k)-pose[:,3])@pose[:,:3]

    for s,m,e,hs in PATHS:
        lengths=[float(np.linalg.norm(poses[i][2]-poses[j][2])) for i,j in ((s,e),(s,m),(m,e))]
        if max(lengths[1:])>=lengths[0]:
            raise ValueError("Bridge is not composed of shorter moves")
        for obj in TARGETS:
            seed,mid,end=observed(s,obj,3),observed(m,obj),observed(e,obj)
            if min(map(len,(seed,mid,end)))==0:
                rows.append(dict(seed=s,object=obj,skipped="Missing visible observations"))
                continue
            # Under measured poses, overlapping surface pixels provide a
            # diagnostic, not a solution for estimating registration.
            def overlap(cloud,view):
                d,masks=fields[view]; p,k,_=poses[view]
                z,_=_project(cloud,np.full(len(cloud),obj),p,k,d.shape,0)
                valid=masks.get(obj,np.zeros(d.shape,bool))&(d>0)&np.isfinite(z)
                return dict(projected_pixels=int(valid.sum()),
                            depth_agreeing_pixels=int((valid&(abs(z-d)<=.025)).sum()))
            overlap_report=dict(jump=overlap(seed,e),first_step=overlap(seed,m),
                                second_step=overlap(observed(m,obj,3),e))
            background=observed(s,0,4)

            def correct(cloud):
                xyz=np.concatenate((background,cloud))
                ids=np.concatenate((np.zeros(len(background),int),np.full(len(cloud),obj)))
                result=[]
                for v in hs:
                    pose,k,_=poses[v]
                    d,masks=fields[v]
                    z,owner=_project(xyz,ids,pose,k,d.shape,0)
                    result.append((masks.get(obj,np.zeros(d.shape,bool)) &
                                   (d>0)&(owner==obj)&(abs(z-d)<=.025)).ravel())
                return np.concatenate(result)

            start=correct(seed)
            scores=[]
            for draw in DRAWS:
                direct,first,last=matched_additions(seed,mid,end,draw=draw)
                both=np.concatenate((first,last))
                result=dict(draw=draw,added=len(direct))
                for name,cloud in (("jump",direct),("steps",both)):
                    q=correct(np.concatenate((seed,cloud)))
                    result[name]=dict(gained=int(sum(q&~start)),lost=int(sum(start&~q)))
                scores.append(result)
                if export and draw==DRAWS[0]:
                    pose=poses[hs[0]][0]
                    display=lambda v:(v@pose[:,:3].T+pose[:,3])*[1,-1,1]
                    np.savez(export/f"{s}-{obj}.npz",seed=display(seed),jump=display(direct),
                             mid=display(first),end=display(last))
            rows.append(dict(seed=s,bridge=m,end=e,object=obj,heldout=hs,
                             travel_m=lengths,overlap=overlap_report,scores=scores))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--export",type=Path,help="Existing directory for draw-11 visualization NPZs")
    a=p.parse_args()
    print(json.dumps(replay(a.archive,export=a.export),indent=2))
