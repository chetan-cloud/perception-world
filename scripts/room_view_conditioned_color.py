"""Check original-view RGB transfer without changing any reconstructed point."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import minimum_filter

from perception.reconstruction.benchmark import render_depth
from scripts.learned_depth_gap_loop import room_scene
from scripts.mipnerf_dense_loop import arrays
from scripts.mipnerf_room_bench import accuracy
from scripts.mipnerf_shadow_ablation import luma
from scripts.observed_surface_bench import paint,project


def supported_colors(points,known,photos,poses,k):
    """Collect source RGB only where the projected point is consistent with 3D."""
    shape=photos[0].shape[:2]
    colors=np.zeros((len(photos),len(points),3),dtype=np.uint8)
    seen=np.zeros(colors.shape[:2],bool)
    for i,(pic,cam) in enumerate(zip(photos,poses)):
        baseline=minimum_filter(render_depth(known,cam,k,shape),size=3,
                                mode="constant",cval=np.inf)
        ids,uv,z=project(points,cam,k,shape)
        x,y=uv.T
        measured=baseline[y,x]
        agree=np.isfinite(measured)&(abs(measured-z)<.025*z)
        colors[i,ids[agree]]=pic[y[agree],x[agree]]
        seen[i,ids[agree]]=True
    return colors,seen


def appearance(points,original,samples,seen,source_centers,target,neighbors=2):
    """Select only nearby, unoccluded recorded colors; default to original when none."""
    distances=np.linalg.norm(source_centers-target,axis=1)
    rank=np.argsort(distances)
    if neighbors==1:
        rgb=original.copy()
        assigned=np.zeros(len(points),bool)
        for i in rank:
            k=seen[i]&~assigned
            rgb[k]=samples[i,k]
            assigned|=k
        return rgb
    weights=1/(distances+.04*max(np.median(distances),1.e-6))**2
    fill=np.zeros(len(points),int);denom=np.zeros(len(points));rgb=np.zeros((len(points),3))
    for i in rank:
        k=seen[i]&(fill<neighbors)
        denom[k]+=weights[i]
        rgb[k]+=weights[i]*samples[i,k]
        fill[k]+=1
    out=original.copy()
    ok=denom>0
    out[ok]=np.round(rgb[ok]/denom[ok,None]).astype(np.uint8)
    return out


def main():
    import pycolmap as c
    p=argparse.ArgumentParser(description=__doc__)
    for q in ("dataset","proposals","output"):p.add_argument(q,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    known,nominal,poses,k,names,imgs=room_scene(a.dataset)
    with np.load(a.proposals,allow_pickle=False) as f:
        q,cc=f["points"],f["colors"]
    geom=np.concatenate((known,q))
    original=np.concatenate((nominal,cc))
    samples,seen=supported_colors(geom,geom,imgs,poses,k)
    np.savez_compressed(a.output/"color_atlas.npz",samples=samples,seen=seen)
    # No held-out colors or poses enter the per-source atlas.
    scene=c.Reconstruction(a.dataset/"raw")
    align,hold=arrays(scene,a.dataset/"raw",poses,names,k)
    s,r,t=align
    v=geom@r.T*s+t
    sources=poses[:,:3,3]@r.T*s+t
    report={}
    for j,(cam,truth,truth_depth) in enumerate(hold):
        base,dep=paint(v,original,cam,k,truth.shape[:2])
        observed=np.isfinite(dep)
        # Shared-depth pixel selection is identical for all color methods.
        valid_ref=np.isfinite(truth_depth)
        depth_ok=np.zeros_like(observed)
        depth_ok[valid_ref]=abs(dep[valid_ref]-truth_depth[valid_ref])<=.02*truth_depth[valid_ref]
        dark=luma(truth)<45
        results={}
        for label,n in [("static",0),("closest",1),("blend_two",2)]:
            if n:
                color=appearance(geom,original,samples,seen,sources,cam[:3,3],neighbors=n)
                image,check=paint(v,color,cam,k,truth.shape[:2])
                assert np.array_equal(dep,check)
            else:image=base
            e=abs(image.astype(float)-truth).mean(axis=2)
            class_masks=dict(all=observed,dark=observed&dark,depth_checked=depth_ok)
            results[label]={key:dict(pixels=int(mask.sum()),rgb_mae=float(e[mask].mean()))
                            for key,mask in class_masks.items() if mask.any()}
        report[str(j)]=results
    out=dict(input_images=len(imgs),points=len(geom),visible_source_fraction=float(seen.any(0).mean()),
             overlap_source_fraction=float((seen.sum(0)>=2).mean()),heldout=report)
    (a.output/"report.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))


if __name__=="__main__":main()
