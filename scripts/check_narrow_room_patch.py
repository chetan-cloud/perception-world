"""Compare a localized generated texture with real-photo transfer on the same 3D support."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import minimum_filter

from perception.reconstruction.benchmark import camera_points, fit_similarity, render_depth
from scripts.check_generated_room_view import err,pairs
from scripts.observed_surface_bench import project


def main():
    a=argparse.ArgumentParser(description=__doc__)
    for n in ("room","meta","proposal","out"):a.add_argument(n,type=Path)
    o=a.parse_args();o.out.mkdir(parents=True,exist_ok=True)
    with np.load(o.meta) as f:patch,known,depth,crop=(f[n] for n in ("patch","known_rgb","depth","crop"))
    with np.load(o.room/"generation/target-meta.npz") as f: scene_gap=f["mask"]
    with np.load(o.room/"generation/ref-cameras.npz") as f: centers,target=f["centers"],f["cam"]
    with np.load(o.room/"verified/geometry.npz") as f:
        poses,k,names=(f[n] for n in ("poses","intrinsics","image_names"))
        base=np.concatenate((f["points"],f["fill"]))
    with np.load(o.room/"object-mesh-final/segmented-inputs.npz") as f: masks=f["labels"]
    info=json.loads((o.room/"object-mesh-final/report.json").read_text())
    stage=json.loads((o.meta.parent/"stage-report.json").read_text())
    key=stage["instance_id"]
    identity={2:key}
    identity.update({q["input_view"]:q["matched_instance"] for q in info["links"] if q["anchor_id"]==key})
    metric,r,t,_=fit_similarity(poses[:,:3,3],centers)
    mp=poses.copy()
    mp[:,:3,:3]=r@poses[:,:3,:3]
    mp[:,:3,3]=poses[:,:3,3]@r.T*metric+t
    metric_base=base@r.T*metric+t
    x0,y0,x1,y1=map(int,crop);cut=np.s_[y0:y1,x0:x1]
    h,w=patch.shape
    proposal=np.asarray(Image.open(o.proposal).convert("RGB").resize((x1-x0,y1-y0),Image.Resampling.LANCZOS))
    observed=known[cut]
    x,y=pairs(proposal,observed,region_b=~scene_gap[cut])
    affine=None
    if len(x)>=3:
        affine,ins=cv2.estimateAffinePartial2D(x,y,ransacReprojThreshold=2.5,maxIters=2000,confidence=.995)
    n=int(ins.sum()) if affine is not None else 0
    span=(np.ptp(y[ins.ravel().astype(bool)],axis=0)/[x1-x0,y1-y0]).tolist() if n>1 else [0.,0.]
    # Never align to the withheld photo. It is evaluation-only.
    reg=proposal if affine is None else cv2.warpAffine(proposal,affine,(x1-x0,y1-y0),borderMode=cv2.BORDER_REFLECT_101)
    ys,xs=np.where(patch&np.isfinite(depth))
    world=camera_points(xs,ys,depth[ys,xs],k)@target[:3,:3].T+target[:3,3]
    all_cols=np.full((len(world),len(poses),3),np.nan)
    for j,inst in identity.items():
        photo=np.asarray(Image.open(o.room/"verified/input_rgb"/names[j]).convert("RGB"))
        ids,uv,z=project(world,mp[j],k,(h,w));u,v=uv.T
        ref=minimum_filter(render_depth(metric_base,mp[j],k,(h,w)),size=3,mode="constant",cval=np.inf)[v,u]
        safe=(masks[j][v,u]==inst)&(~np.isfinite(ref)|(abs(ref-z)<=.025*z))
        all_cols[ids[safe],j]=photo[v[safe],u[safe]]
    nview=np.isfinite(all_cols[:,:,0]).sum(1)
    has=nview>0
    real=np.zeros_like(known)
    real[ys[has],xs[has]]=np.rint(np.nanmedian(all_cols[has],axis=1)).astype(np.uint8)
    use_real=np.zeros_like(patch);use_real[ys[has],xs[has]]=True
    two=nview>=2
    np.savez_compressed(o.out/"photo_backed_surface.npz",points=world[two],
                        colors=real[ys[two],xs[two]],real_view_support=nview[two])
    generated=np.zeros_like(known);generated[cut]=reg
    raw_gen=np.zeros_like(known);raw_gen[cut]=proposal
    simple=cv2.inpaint(known,np.uint8(scene_gap)*255,5,cv2.INPAINT_TELEA)
    truth=np.asarray(Image.open(o.room/"raw"/"DSCF4671.JPG").convert("RGB"))
    report=dict(anchor_matches=len(x),anchor_inliers=n,anchor_spread=span,requested_pixels=int(patch.sum()),
                projected_surface_depth_pixels=len(xs),real_color_available=int(has.sum()),
                two_source_color_pixels=int((nview>=2).sum()),
                full_patch_rgb_error=dict(simple=err(simple,truth,patch),generation=err(raw_gen,truth,patch),
                                          registered_generation=err(generated,truth,patch)),
                matched_subset_rgb_error=dict(real_photo_transfer=err(real,truth,use_real),
                   simple=err(simple,truth,use_real),registered_generation=err(generated,truth,use_real)))
    panels=[truth,known,np.where(use_real[:,:,None],real,known),np.where(patch[:,:,None],generated,known)]
    card=Image.new("RGB",(1300,1110),(13,18,24)); dr=ImageDraw.Draw(card)
    big=ImageFont.truetype("DejaVuSans.ttf",34); small=ImageFont.truetype("DejaVuSans.ttf",22)
    dr.text((18,15),"Targeted tabletop experiment",font=big,fill="white")
    dr.text((18,65),"Real-photo projection and localized generation, compared on one withheld angle.",
            font=small,fill=(189,206,220))
    for i,(label,img) in enumerate(zip(("Actual withheld crop","Current 3D render","Transfer real photo pixels","Generated texture proposal"),panels)):
        x0p=18+(i%2)*640;y0p=119+(i//2)*477
        dr.text((x0p,y0p),label,font=small,fill="white")
        p0=Image.fromarray(img[cut]);scale=min(605/p0.width,431/p0.height)
        p0=p0.resize((int(p0.width*scale),int(p0.height*scale)),Image.Resampling.BICUBIC)
        card.paste(p0,(x0p,y0p+30))
    card.save(o.out/"Living room - tabletop patch test.png")
    (o.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":main()
