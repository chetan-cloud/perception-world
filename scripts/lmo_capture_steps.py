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


def choose_bridge(scores, *, min_hits=20, min_fraction=.04):
    """Require evidence in both directions on both legs, or abstain."""
    options=[]
    for frame,legs in scores.items():
        if len(legs)!=4:
            raise ValueError("Expected four directed overlap witnesses")
        ratios=[hits/n if n else 0. for hits,n in legs]
        if all(hits>=min_hits for hits,_ in legs) and min(ratios)>=min_fraction:
            options.append((min(ratios),sum(h for h,_ in legs),-frame))
    return -max(options)[2] if options else None


def directed_overlap(cloud, pose, k, depth, mask):
    """Count source samples supported by same-object depth in another view."""
    z,_=_project(cloud,np.ones(len(cloud),int),pose,k,depth.shape,0)
    valid=mask & (depth>0) & np.isfinite(z)
    return dict(projected_pixels=int(valid.sum()),
                depth_agreeing_pixels=int((valid & (abs(z-depth)<=.025)).sum()))


def cabinet_positive_control(fixture):
    """Verify the bridge gate on adjacent, labeled RGB-D cabinet views."""
    from perception.reconstruction.benchmark import TUM_FR3_K
    from scripts.cabinet_object_fusion import label_grid

    frames=json.loads((fixture/"frames.json").read_text())["frames"]
    if [f["rgb_index"] for f in frames[:3]]!=[30,36,42]:
        raise ValueError("Expected the adjacent cabinet fixture")
    with np.load(fixture/"measured.npz",allow_pickle=False) as data:
        depths,poses=data["input_depth_m"],data["input_c2w"]
    clouds,views=[],[]
    for i,(d,p) in enumerate(zip(depths,poses,strict=True)):
        r,t=p[:3,:3],p[:3,3]
        mask=label_grid(i)[0]>0
        y,x=np.mgrid[0:d.shape[0]:3,0:d.shape[1]:3]
        ok=mask[y,x]&(d[y,x]>0)
        local=camera_points(x[ok],y[ok],d[y[ok],x[ok]],TUM_FR3_K)
        clouds.append(local@r.T+t)
        views.append((np.column_stack((r.T,-r.T@t)),TUM_FR3_K,d,mask))
    legs=[(directed_overlap(clouds[i],*views[j])["depth_agreeing_pixels"],len(clouds[i]))
          for i,j in ((0,1),(1,0),(1,2),(2,1))]
    return dict(selected=choose_bridge({36:legs}),witnesses=legs)


def replay(archive, *, export=None, overlap_bridge=False):
    rows=[]
    with ZipFile(archive) as z:
        def image(path):
            with Image.open(BytesIO(z.read(f"{SCENE}/{path}.png"))) as im:
                return np.asarray(im)

        cams,gt=(json.loads(z.read(f"{SCENE}/{p}.json"))
                 for p in ("scene_camera","scene_gt"))
        poses={}
        fields={}
        seed_frames={p for s,m,e,hs in PATHS for p in (s,m,e,*hs)}
        for frame in (sorted(map(int,cams)) if overlap_bridge else sorted(seed_frames)):
            g=gt[str(frame)]
            anchors=[a for a in g if a["obj_id"]==ANCHOR_OBJECT]
            if len(anchors)!=1:
                continue
            anchor=anchors[0]
            r=np.asarray(anchor["cam_R_m2c"]).reshape(3,3)
            u,_,vt=np.linalg.svd(r)
            if np.linalg.det(u@vt)<=0 or np.max(abs(r@r.T-np.eye(3)))>.005:
                if frame in seed_frames:
                    raise ValueError("Invalid benchmark rotation")
                continue
            r=u@vt
            t=np.asarray(anchor["cam_t_m2c"])/1000
            pose=np.column_stack((r,t))
            k=np.asarray(cams[str(frame)]["cam_K"]).reshape(3,3)
            poses[frame]=(pose,k,-r.T@t)
        pools={}
        if overlap_bridge:
            excluded={h for s,m,e,hs in PATHS for h in (s,e,*hs)}
            for s,m,e,_ in PATHS:
                start,end=poses[s][2],poses[e][2]
                dist=np.linalg.norm(start-end)
                pools[s]=[i for i,(_,_,p) in poses.items() if i not in excluded
                          and max(np.linalg.norm(p-start),np.linalg.norm(p-end))<=.90*dist]
        read_frames=seed_frames.union(*(set(v) for v in pools.values()))
        for frame in sorted(read_frames):
            g=gt[str(frame)]
            d=image(f"depth/{frame:06d}").astype(float)*cams[str(frame)]["depth_scale"]/1000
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
                return directed_overlap(cloud,p,k,d,masks.get(obj,np.zeros(d.shape,bool)))
            overlap_report=dict(jump=overlap(seed,e),first_step=overlap(seed,m),
                                second_step=overlap(observed(m,obj,3),e))
            bridge_info={}
            extra=None
            if overlap_bridge:
                e_sparse=observed(e,obj,3)
                witnesses={}
                for i in pools[s]:
                    cloud=observed(i,obj,3)
                    pairs=((seed,i),(cloud,s),(cloud,e),(e_sparse,i))
                    witnesses[i]=[(overlap(p,v)["depth_agreeing_pixels"],len(p)) for p,v in pairs]
                selected=choose_bridge(witnesses)
                bridge_info=dict(selected=selected,pose_pool=len(pools[s]),
                                 witnesses=witnesses)
                if selected is not None:
                    extra=observed(selected,obj)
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
                cap=300
                if extra is not None:
                    cap=min(len(matched_additions(seed,mid,end,draw=draw)[0]),
                            len(matched_additions(seed,extra,end,draw=draw)[0]))
                direct,first,last=matched_additions(seed,mid,end,draw=draw,cap=cap)
                both=np.concatenate((first,last))
                result=dict(draw=draw,added=len(direct))
                options=[("jump",direct),("steps",both)]
                if extra is not None and cap>0:
                    _,b,c=matched_additions(seed,extra,end,draw=draw,cap=cap)
                    options.append(("overlap_bridge",np.concatenate((b,c))))
                for name,cloud in options:
                    q=correct(np.concatenate((seed,cloud)))
                    result[name]=dict(gained=int(sum(q&~start)),lost=int(sum(start&~q)))
                scores.append(result)
                if export and draw==DRAWS[0]:
                    pose=poses[hs[0]][0]
                    display=lambda v:(v@pose[:,:3].T+pose[:,3])*[1,-1,1]
                    np.savez(export/f"{s}-{obj}.npz",seed=display(seed),jump=display(direct),
                             mid=display(first),end=display(last))
            rows.append(dict(seed=s,bridge=m,end=e,object=obj,heldout=hs,
                             travel_m=lengths,overlap=overlap_report,scores=scores,
                             **({"bridge_selection":bridge_info} if overlap_bridge else {})))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--export",type=Path,help="Existing directory for draw-11 visualization NPZs")
    p.add_argument("--overlap-bridge",action="store_true",help="Test a bridge chosen by pairwise measured overlap")
    p.add_argument("--cabinet-fixture",type=Path,help="Also run the real adjacent-view positive control")
    a=p.parse_args()
    result=replay(a.archive,export=a.export,overlap_bridge=a.overlap_bridge)
    if a.cabinet_fixture:
        result=dict(lmo=result,cabinet=cabinet_positive_control(a.cabinet_fixture))
    print(json.dumps(result,indent=2))
