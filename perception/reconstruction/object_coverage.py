"""Opt-in display sufficiency from depth agreement across reference viewpoints."""
import argparse
import json
from pathlib import Path

import numpy as np


def _project(points, ids, pose, k, shape, radius):
    """Depth-buffer the entire scene; conflicting nearest owners are unknown."""
    h,w=shape
    q=points @ pose[:,:3].T+pose[:,3]
    p=q @ k.T
    uv=np.divide(p[:,:2],p[:,2,None],out=np.full_like(p[:,:2],np.nan),
                 where=p[:,2,None]>1e-6)
    uv=np.floor(uv+.5)
    ok=(q[:,2]>1e-6)&(uv[:,0]>=-radius)&(uv[:,0]<w+radius)&(
        uv[:,1]>=-radius)&(uv[:,1]<h+radius)
    x,y=uv[ok].astype(int).T
    z,owner=q[ok,2],ids[ok]
    hits=[]
    pred=np.full(h*w,np.inf)
    lo=np.full(h*w,np.iinfo(np.int64).max,dtype=np.int64)
    hi=np.full(h*w,-2,dtype=np.int64)
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            u,v=x+dx,y+dy
            valid=(u>=0)&(u<w)&(v>=0)&(v<h)
            pix=v[valid]*w+u[valid]
            a,b=z[valid],owner[valid]
            np.minimum.at(pred,pix,a)
            hits.append((pix,a,b))
    for pix,a,b in hits:
        tie=abs(a-pred[pix])<=1e-6
        np.minimum.at(lo,pix[tie],b[tie])
        np.maximum.at(hi,pix[tie],b[tie])
    return pred.reshape(shape),np.where(lo==hi,hi,-1).reshape(shape)


def assess(points, ids, views, *, depth_tolerance=.025, min_coverage=.80,
           min_depth_fraction=.80, min_angle_deg=25., min_mask_pixels=64, radius=0):
    """Certify observed surface coverage, not a watertight or unseen surface.

    Each view is (world_to_camera [3,4], K, depth [H,W], stable labels [H,W]).
    Missing, tiny or fully occluded masks do not count as an extra angle.
    A sizable mask with inadequate depth or poor agreement keeps the object
    unresolved, even if it meets the requirement in two other views.
    """
    points,ids=map(np.asarray,(points,ids))
    if (points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all()
            or ids.shape!=(len(points),) or not np.issubdtype(ids.dtype,np.signedinteger)
            or (ids< -1).any() or not np.isfinite([depth_tolerance,min_coverage,
                min_depth_fraction,min_angle_deg]).all()
            or depth_tolerance<=0 or not 0<min_coverage<=1 or not 0<min_depth_fraction<=1
            or not 0<min_angle_deg<=180 or type(min_mask_pixels) is not int or min_mask_pixels<1
            or type(radius) is not int or not 0<=radius<=2):
        raise ValueError("Invalid cloud or coverage policy")
    objects={int(i) for i in np.unique(ids[ids>0])}
    formatted=[]
    for pose,k,depth,labels in views:
        pose,k,depth,labels=map(np.asarray,(pose,k,depth,labels))
        if (pose.shape!=(3,4) or k.shape!=(3,3) or depth.ndim!=2
                or labels.shape!=depth.shape or not np.issubdtype(labels.dtype,np.signedinteger)
                or (labels< -1).any() or not np.isfinite(pose).all() or not np.isfinite(k).all()
                or not np.allclose(pose[:,:3] @ pose[:,:3].T,np.eye(3),atol=1e-5)
                or np.linalg.det(pose[:,:3])<=0):
            raise ValueError("Expected valid camera and depth/label grids")
        objects.update(int(j) for j in np.unique(labels[labels>0]))
        formatted.append((pose,k,depth,labels))
    rows={i:[] for i in sorted(objects)}
    rays={i:[] for i in rows}
    centers={i:np.median(points[ids==i],axis=0) for i in rows if np.any(ids==i)}
    for n,(pose,k,depth,labels) in enumerate(formatted):
        estimate,owner=_project(points,ids,pose,k,depth.shape,radius)
        valid=np.isfinite(depth)&(depth>0)
        camera=-pose[:,:3].T @ pose[:,3]
        for i in rows:
            mask=labels==i
            total=int(mask.sum())
            if not total:
                continue
            measurable=mask & valid
            available=int(measurable.sum())
            hits=int(np.sum((owner[measurable]==i)&(
                abs(estimate[measurable]-depth[measurable])<=depth_tolerance)))
            score=hits/available if available else 0.
            state="small_mask" if total<min_mask_pixels else (
                "missing_depth" if available<min_depth_fraction*total else (
                 "supported" if score>=min_coverage else "incomplete"))
            rows[i].append(dict(view=n,mask_pixels=total,measured_pixels=available,
                                covered_pixels=hits,coverage=score,state=state))
            if state=="supported" and i in centers:
                ray=camera-centers[i]
                dist=np.linalg.norm(ray)
                if dist>1e-9:
                    rays[i].append(ray/dist)
    report={}
    for i,record in rows.items():
        angle=max((float(np.rad2deg(np.arccos(np.clip(a@b,-1,1))))
                   for j,a in enumerate(rays[i]) for b in rays[i][j+1:]),default=0.)
        unresolved=any(v["state"] in ("missing_depth","incomplete") for v in record)
        report[i]=dict(geometry_sufficient=bool(not unresolved and angle>=min_angle_deg),
                       support_angle_deg=angle,views=record)
    return report


def update_evidence(rows, previous):
    """Keep identity/reference status independent of the geometry calculation."""
    from .uncertain_preview import PreviewEvidence

    flags={}
    for i,result in rows.items():
        info=previous.get(str(i),previous.get(i,{}))
        flags[i]=PreviewEvidence(info.get("usable_reference",False),
                                 info.get("confident_identity",False),
                                 result["geometry_sufficient"])
    return flags


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cloud",type=Path,help="NPZ with xyz (meters) and stable ids")
    p.add_argument("views",type=Path,help="NPZ with batched world_to_camera, intrinsics, depth (meters), labels")
    p.add_argument("output",type=Path,help="New viewer evidence JSON file")
    p.add_argument("--evidence",type=Path,help="Preserve existing identity and reference flags")
    a=p.parse_args()
    previous=json.loads(a.evidence.read_text()) if a.evidence else {}
    with np.load(a.cloud,allow_pickle=False) as c,np.load(a.views,allow_pickle=False) as v:
        arrays=[v[k] for k in ("world_to_camera","intrinsics","depth","labels")]
        rows=assess(c["xyz"],c["ids"],zip(*arrays,strict=True))
    flags=update_evidence(rows,previous)
    with a.output.open("x",encoding="utf-8") as f:
        json.dump({i:vars(v) for i,v in flags.items()},f,indent=2)
    print(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
