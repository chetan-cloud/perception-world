"""Use a pretrained relative-depth prior with real multi-view consistency checks."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter,minimum_filter

from perception.reconstruction.benchmark import TUM_FR3_K,camera_points,fit_similarity,render_depth
from scripts.mipnerf_dense_loop import arrays,grade
from scripts.mipnerf_shadow_ablation import luma,report_group
from scripts.mipnerf_room_bench import accuracy
from scripts.observed_surface_bench import project,paint,score


def infer(relative_model, rgb, long_edge=518):
    import cv2
    h,w=rgb.shape[:2]
    size=[round(n/max(h,w)*long_edge/14)*14 for n in (w,h)]
    proc=cv2.resize(rgb,size,interpolation=cv2.INTER_CUBIC).astype(np.float32)/255
    proc=(proc-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    x=np.ascontiguousarray(proc.transpose(2,0,1)[None])
    y=np.asarray(relative_model.run(None,{relative_model.get_inputs()[0].name:x})[0]).squeeze()
    return cv2.resize(y,(w,h),interpolation=cv2.INTER_CUBIC).astype(float)


def align_depth(prior,z):
    """Fit positive scale and bias for relative inverse depth using observed anchors."""
    valid=np.isfinite(prior)&np.isfinite(z)&(z>0)
    y,x=np.where(valid)
    if len(x)<300:raise ValueError("Insufficient anchors for learned depth")
    scale=float(np.median(z[valid]))
    base=prior[valid]
    center=float(np.median(base))
    spread=float(np.quantile(base,.9)-np.quantile(base,.1))
    if spread<=1e-7:raise ValueError("Flat learned depth map")
    features=np.column_stack(((base-center)/spread,np.ones(len(base))))
    target=scale/z[valid]
    test=((x//12+3*y//12)%5)==0
    keep=~test
    for _ in range(5):
        w,b=np.linalg.lstsq(features[keep],target[keep],rcond=None)[0]
        residual=abs(features@np.array([w,b])-target)
        # Fit robustly but report the anchors we never used.
        keep=(~test)&(residual<=np.quantile(residual[~test],.72))
    if w<=0 or keep.sum()<120:raise ValueError("Inconsistent inverse-depth anchors")
    inv=w*(prior-center)/spread+b
    error=abs(features[test]@np.array([w,b])-target[test])/target[test]
    return inv,scale,valid,dict(anchors=len(base),heldout_anchor_median_inverse_relative_error=float(np.median(error)))


def adjust_local(inv,scale,valid,anchors,sigma,*,edge_aware=False):
    """Smooth anchor residuals, optionally without crossing predicted depth layers."""
    if not sigma:return inv.copy()
    safe=valid & (inv>0)
    observed=np.zeros_like(inv)
    observed[safe]=np.clip(scale/anchors[safe]-inv[safe],-.16,.16)
    if not edge_aware:
        density=gaussian_filter(safe.astype(float),sigma)
        residual=gaussian_filter(observed,sigma)/np.maximum(.03,density)
        return inv+residual*np.minimum(1,density/.16)
    lo,hi=np.quantile(inv[safe],[.02,.98])
    if hi-lo<1e-5:return inv.copy()
    # Edge-guided residual pooling: nearby image pixels contribute only when
    # their proposed inverse depths are also similar.
    guide=np.clip((inv-lo)/(hi-lo),0,1)
    steps=np.linspace(0,1,7)
    weighted=np.zeros_like(inv)
    mass=np.zeros_like(inv)
    for center in steps:
        membership=np.maximum(0,1-6*abs(guide-center))
        pool=gaussian_filter(membership*safe,sigma)
        residual=gaussian_filter(observed*membership,sigma)/np.maximum(.013,pool)
        weighted+=membership*residual*np.minimum(1,pool/.12)
        mass+=membership
    return inv+weighted/np.maximum(.01,mass)


def synthesize(photos,poses,k,original,raw,sigma,edge_aware=False):
    result=[];describe=[]
    for i,(rel,z) in enumerate(zip(raw,original)):
        inv,scale,valid,report=align_depth(rel,z)
        adj=adjust_local(inv,scale,valid,z,sigma,edge_aware=edge_aware)
        near,far=np.quantile(z[valid],[.02,.98])*[.80,1.22]
        p=np.divide(scale,adj,out=np.full_like(adj,np.inf),where=adj>0)
        p[(p<near)|(p>far)]=np.inf
        result.append(p);describe.append(report)
    return result,describe


def prepare_votes(photos,poses,k,known,learned,sigma,*,max_color_error=24,texture_gate=False):
    """Collect independent original-camera consistency observations for each gap."""
    h,w=photos[0].shape[:2]
    broad=[minimum_filter(z,size=3,mode="constant",cval=np.inf) for z in known]
    detail=[]; texture=[]
    if texture_gate:
        for pic in photos:
            light=luma(pic)
            high=light-gaussian_filter(light,2)
            detail.append(high)
            texture.append(np.sqrt(np.maximum(0,gaussian_filter(high*high,2))))
    out=[]
    for i,(pic,cam,d) in enumerate(zip(photos,poses,learned)):
        z0=broad[i]
        # Only draw into real input pixels missing point-cloud geometry.
        ok=~np.isfinite(z0)&np.isfinite(d)
        y,x=np.where(ok)
        zz=d[y,x]
        cand=camera_points(x,y,zz,k)@cam[:3,:3].T+cam[:3,3]
        colors=pic[y,x]
        tolerance=np.full((len(photos)-1,len(x)),np.inf,dtype=np.float32)
        anchored=np.zeros((len(photos)-1,len(x)),bool)
        reject=np.zeros(len(x),bool)
        slot=0
        for j,other in enumerate(poses):
            if i==j:continue
            ix,uv,depth=project(cand,other,k,(h,w));u,v=uv.T
            base=broad[j][v,u]
            m=learned[j][v,u]
            finite=np.isfinite(base)
            delta=np.full(len(ix),np.inf)
            actual=np.where(finite,base,m)
            good_depth=np.isfinite(actual)
            delta[good_depth]=abs(actual[good_depth]-depth[good_depth])/depth[good_depth]
            looks=(abs(photos[j][v,u].astype(float)-colors[ix]).mean(1)<=max_color_error)
            if texture_gate:
                ti=texture[i][y[ix],x[ix]]
                tj=texture[j][v,u]
                stable_patch=(np.minimum(ti,tj)>=3.0)&(abs(ti-tj)<=9.0)&(
                    abs(detail[i][y[ix],x[ix]]-detail[j][v,u])<=12.0)
                looks &= finite|stable_patch
            tolerance[slot,ix[looks]]=delta[looks]
            anchored[slot,ix[finite&looks]]=True
            # A substantially nearer proposal is contradicted by the original cloud.
            reject[ix]|=finite&(depth<.965*base)
            slot+=1
        out.append((cand,colors,tolerance,anchored,reject))
    return out


def variants(prepared,threshold,views,needs_anchor,scale):
    p=[];c=[]
    for points,colors,votes,anchors,reject in prepared:
        v=votes<=threshold
        keep=(v.sum(0)>=views)&~reject
        if needs_anchor:keep&=(v&anchors).any(0)
        p.append(points[keep]);c.append(colors[keep])
    pt=np.concatenate(p);col=np.concatenate(c)
    if len(pt):
        _,idx=np.unique(np.floor(pt/(.0016*scale)),axis=0,return_index=True)
        return pt[idx],col[idx]
    return pt,col


def room_scene(root, run=None):
    explicit_run=run is not None
    run=run or root/"verified"
    with np.load(run/"geometry.npz") as f:
        points=np.concatenate((f["points"],f["fill"]))
        rgb=np.concatenate((f["colors"],f["fill_colors"]))
        poses,k,names=(f[q] for q in ("poses","intrinsics","image_names"))
    if not explicit_run:
        with np.load(root/"shadow-selective/dark-additions.npz") as sh,np.load(root/"auto-dark/auto-dark.npz") as au:
            points=np.concatenate((points,sh["points"],au["points"]))
            rgb=np.concatenate((rgb,sh["colors"],au["colors"]))
    imgs=[np.array(Image.open(run/"input_rgb"/n).convert("RGB")) for n in names]
    return points,rgb,poses,k,names,imgs


def tum_scene(root, fixture=None, baseline=None):
    fixture=fixture or root/"whole-rgb-five"
    baseline=baseline or root/"whole-rgb-five-result"
    with np.load(baseline/"reconstruction.npz") as f:
        points,colors,poses,names=(f[q] for q in ("points","colors","camera_to_world","image_names"))
    imgs=[np.array(Image.open(fixture/"input_rgb"/n).convert("RGB")) for n in names]
    return points,colors,poses,TUM_FR3_K,names,imgs


def evaluate_room(align,holdouts,k,base,points,colors):
    s,r,t=align
    out={}
    for (cam,photo,truth),z0 in zip(holdouts,base):
        _,z1=paint(points@r.T*s+t,colors,cam,k,photo.shape[:2])
        z1=minimum_filter(z1,size=3,mode="constant",cval=np.inf)
        d=np.where(np.isfinite(z0),z0,z1)
        _,agree=accuracy(d,truth)
        groups=dict(all=np.ones_like(agree,bool),dark=luma(photo)<45,bright=luma(photo)>=115)
        for g,mask in groups.items():
            report=report_group(mask,truth,d,agree)
            if g not in out:out[g]=dict.fromkeys(report,0)
            for k0,v in report.items():out[g][k0]+=v
    return out


def main():
    import onnxruntime as ort
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path);p.add_argument("dataset",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--scene",choices=["room","tum"],required=True)
    p.add_argument("--resolution",type=int,default=518)
    p.add_argument("--edge-aware",action="store_true")
    p.add_argument("--alt-prior",type=Path)
    p.add_argument("--sigmas",type=int,nargs="+",default=(0,12,30))
    p.add_argument("--support-views",type=int,nargs="+",default=(2,))
    p.add_argument("--tum-fixture",type=Path)
    p.add_argument("--tum-baseline",type=Path)
    p.add_argument("--room-run",type=Path,help="Explicit five-photo RGB run; disable previous room-specific additions")
    p.add_argument("--texture-gate",action="store_true")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    is_room=a.scene=="room"
    cloud,rgb,poses,k,names,photos=(room_scene(a.dataset,a.room_run) if is_room else
        tum_scene(a.dataset,a.tum_fixture,a.tum_baseline))
    depths=[render_depth(cloud,cam,k,im.shape[:2]) for cam,im in zip(poses,photos)]
    scale=float(np.median([np.median(d[np.isfinite(d)]) for d in depths]))
    cache=a.out/"relative-depth.npz"
    if not cache.exists():
        opts=ort.SessionOptions();opts.intra_op_num_threads=3;opts.inter_op_num_threads=1
        mod=ort.InferenceSession(str(a.model),sess_options=opts,providers=["CPUExecutionProvider"])
        prior=[]
        for name,photo in zip(names,photos):
            prior.append(infer(mod,photo,long_edge=a.resolution))
            print("depth ready",name,flush=True)
        np.savez_compressed(cache,depths=prior)
    else:
        with np.load(cache) as f:prior=f["depths"]

    # Every geometry variant is persisted before reading any held-out photos/depth.
    candidates={}
    calibration={}
    alt=None
    if a.alt_prior:
        with np.load(a.alt_prior) as f:alt=f["depths"]
        if alt.shape!=np.asarray(prior).shape:raise ValueError("Depth priors must cover the same input images")
    settings=[(tol,n,anchor) for n in a.support_views for tol,anchor in
              [(.025,True),(.04,True),(.04,False),(.06,True),(.06,False)]]
    for sig in a.sigmas:
        local,cal=synthesize(photos,poses,k,depths,prior,sig,a.edge_aware)
        calibration[str(sig)]=cal
        if alt is not None:
            alt_local,_=synthesize(photos,poses,k,depths,alt,sig,a.edge_aware)
            joined=[]
            for x,y in zip(local,alt_local):
                valid=np.isfinite(x)&np.isfinite(y)
                valid[valid]=abs(x[valid]-y[valid])<=.065*np.minimum(x[valid],y[valid])
                depth=np.full_like(x,np.inf)
                depth[valid]=2/(1/x[valid]+1/y[valid])
                joined.append(depth)
            local=joined
        geometry=prepare_votes(photos,poses,k,depths,local,sig,texture_gate=a.texture_gate)
        for threshold,support,useanchor in settings:
            label=f"s{sig}-t{int(threshold*1000)}-v{support}-a{int(useanchor)}"
            pts,cols=variants(geometry,threshold,support,useanchor,scale)
            path=a.out/(label+".npz")
            np.savez_compressed(path,points=pts,colors=cols)
            candidates[label]=path
            print("proposal",label,len(pts),flush=True)
    blank=np.empty((0,3))
    report=dict(model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),input_images=len(photos),
                resolution=a.resolution,edge_aware=a.edge_aware,dual_resolution=bool(alt is not None),
                texture_gate=a.texture_gate,calibration=calibration,results={})
    if is_room:
        import pycolmap as c
        align,hold=arrays(c.Reconstruction(a.dataset/"raw"),a.dataset/"raw",poses,names,k)
        s,r,t=align
        old=[minimum_filter(render_depth(cloud@r.T*s+t,cam,k,photo.shape[:2]),
                            size=3,mode="constant",cval=np.inf) for cam,photo,_ in hold]
        judge=lambda pts,cols:evaluate_room(align,hold,k,old,pts,cols)
    else:
        with np.load((a.tum_fixture or a.dataset/"whole-rgb-five")/"measured.npz") as f:
            s,r,t,_=fit_similarity(poses[:,:3,3],f["input_c2w"][[int(Path(n).stem) for n in names],:3,3])
            truth,hold=f["heldout_depth_m"],f["heldout_c2w"]
        def depth(p):
            return minimum_filter(np.stack([render_depth(p@r.T*s+t,cam,k,dep.shape) for cam,dep in zip(hold,truth)]),
                                  size=(1,3,3),mode="constant",cval=np.inf)
        old=depth(cloud)
        judge=lambda pts,cols:score(old,np.where(np.isfinite(old),old,depth(pts)),truth)
    report["baseline"]=judge(blank,blank)
    for label,path in candidates.items():
        with np.load(path) as f: pts,cols=f["points"],f["colors"]
        report["results"][label]=dict(new_points=len(pts),metrics=judge(pts,cols))
        print("checked",label,flush=True)
    (a.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":main()
