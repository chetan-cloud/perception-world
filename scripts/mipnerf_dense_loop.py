"""Compare early stereo matching and later fill stencil on the original room."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import minimum_filter

from perception.reconstruction.benchmark import fit_similarity, render_depth
from scripts.mipnerf_room_bench import TEST, camera_pose, shape_k, name, accuracy
from scripts.mipnerf_shadow_ablation import luma, report_group
from scripts.observed_surface_bench import complete, paint, splat_rgb
from scripts.whole_rgb_baseline import dense_reconstruct

ARMS={
    "raw_baseline": (1.,0.),
    "early_shadow": (.5,0.),
    "early_detail": (.8,.33),
    "shadow_detail": (.5,.33),
}


def arrays(ref,raw,poses,names,k):
    centers=np.stack([camera_pose(ref.find_image_with_name(n)) for n in names])[:,:3,3]
    s,r,t,_=fit_similarity(poses[:,:3,3],centers)
    holdout=[]
    for i in TEST:
        im=ref.find_image_with_name(name(i))
        cam=camera_pose(im)
        photo=np.array(Image.open(raw/name(i)).convert("RGB"))
        xyz=np.array([ref.points3D[q.point3D_id].xyz for q in im.points2D if q.has_point3D()])
        z=render_depth(xyz,cam,k,photo.shape[:2])
        holdout.append((cam,photo,z))
    return (s,r,t),holdout


def grade(name,points,colors,k,align,holdouts):
    s,r,t=align
    base={}
    med=[]
    for cam,photo,z in holdouts:
        col,depth=paint(points@r.T*s+t,colors,cam,k,photo.shape[:2])
        buf=minimum_filter(depth,size=3,mode="constant",cval=np.inf)
        _,ok=accuracy(buf,z)
        dark=luma(photo)<45
        bright=luma(photo)>=115
        groups={"all":np.ones_like(ok,bool),"dark":dark,"bright":bright}
        for group,mask in groups.items():
            add=report_group(mask,z,buf,ok)
            if group not in base:base[group]={k:0 for k in add}
            for k0,v in add.items():base[group][k0]+=v
        med.append((splat_rgb(col,depth),buf))
    print(name,json.dumps(base),flush=True)
    return base,med


def montage(path,photo,variants,thumb):
    names=list(variants)
    card=Image.new("RGB",(1410,1050),(13,18,24))
    d=ImageDraw.Draw(card)
    title=ImageFont.truetype("DejaVuSans.ttf",34); small=ImageFont.truetype("DejaVuSans.ttf",19)
    names=["Withheld photo"]+names
    imgs=[photo]+[v for v in variants.values()]
    d.text((16,16),"Recover color from the original pixels",fill="white",font=title)
    d.text((16,62),"All geometry variants use the same five inputs and the same point-render footprint.",
           fill=(185,204,219),font=small)
    for i,(key,im) in enumerate(zip(names,imgs)):
        x=16+(i%3)*463;y=111+(i//3)*432
        d.text((x,y),key,fill="white",font=small)
        img=Image.fromarray(im)
        img.thumbnail((448,394),Image.Resampling.LANCZOS)
        card.paste(img,(x,y+31))
    d.text((16,1010),thumb,fill=(185,204,219),font=small)
    card.save(path)


def main():
    import pycolmap as c
    a=argparse.ArgumentParser(description=__doc__)
    for key in ("raw","baseline","out"):
        a.add_argument(key,type=Path)
    a.add_argument("--resume",action="store_true")
    a.add_argument("--stage",choices=["depth","fill","both"],default="both")
    o=a.parse_args()
    o.out.mkdir(parents=True,exist_ok=o.resume)
    with np.load(o.baseline/"geometry.npz") as f:
        poses,k,names,points,colors=[f[q] for q in ("poses","intrinsics","image_names","points","colors")]
    photo=[np.array(Image.open(o.baseline/"input_rgb"/n).convert("RGB")) for n in names]
    h,w=photo[0].shape[:2]
    ws,hs=w//2,h//2
    small=[np.array(Image.fromarray(x).resize((ws,hs),Image.Resampling.LANCZOS)) for x in photo]
    r=c.Reconstruction(o.baseline/"sfm"/"0")
    sparse=np.stack([p.xyz for p in r.points3D.values()])
    z=(sparse-poses[0,:3,3])@poses[0,:3,2]
    bounds=np.percentile(z[z>0],[5,97])*[.78,1.27]
    scaled=shape_k(k,ws/w,hs/h)
    data={}
    # Compute every depth arm before opening the held-out photos or point tracks.
    for label,(gamma,detail) in ARMS.items():
        path=o.out/(label+".npz")
        if path.exists() and o.resume:
            with np.load(path) as f:data[label]=(f["points"],f["colors"])
            continue
        pts,cs,_=dense_reconstruct(small,poses,scaled,bounds,matching_gamma=gamma,
                                   matching_detail=detail,source_rgb=photo)
        data[label]=(pts,cs)
        np.savez_compressed(path,points=pts,colors=cs)
        print("depth_ready",label,len(pts),flush=True)

    fill={}
    if o.stage!="depth":
        # Use fixed ablations, not a threshold chosen from held-out scores.
        for label in ("raw_baseline","shadow_detail"):
            for radius in (8,12,18):
                key=f"{label}_fill_{radius}"
                path=o.out/(key+".npz")
                q,col=data[label]
                if path.exists() and o.resume:
                    with np.load(path) as f:d,dc=f["points"],f["colors"]
                else:
                    d,dc,_=complete(q,poses,photo,k,edge=radius)
                    np.savez_compressed(path,points=d,colors=dc)
                fill[key]=(q,col,d,dc)
                print("fill_ready",key,len(d),flush=True)

    align,hold=arrays(c.Reconstruction(o.raw),o.raw,poses,names,k)
    report={}
    renders={}
    for label,(q,col) in data.items():
        report[label],renders[label]=grade(label,q,col,k,align,hold)
    for label,(q,col,d,dc) in fill.items():
        # Render the new patches only into empty pixels, so no evaluated original
        # depth pixel is displaced by the completion step.
        _,candidate=grade(label+"_samples",d,dc,k,align,hold)
        base=label.split("_fill_")[0]
        totals={}
        limits=[]
        for (cam,reference,truth),r0,r1 in zip(hold,renders[base],candidate):
            rgb0,z0=r0;rgb1,z1=r1
            known=np.isfinite(z0)
            merged=np.where(known,z0,z1)
            _,agree=accuracy(merged,truth)
            for group,mask in {"all":np.ones_like(known,bool),"dark":luma(reference)<45,
                               "bright":luma(reference)>=115}.items():
                counts=report_group(mask,truth,merged,agree)
                if group not in totals:totals[group]={k0:0 for k0 in counts}
                for n,v in counts.items():totals[group][n]+=v
            limits.append((np.where(known[:,:,None],rgb0,rgb1),merged))
        renders[label]=limits
        report[label]=totals
        print(label,json.dumps(totals),flush=True)
    (o.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    detail_name="shadow_detail"
    picks={"Old stereo":renders["raw_baseline"][1][0],"Shadow contrast":renders["early_shadow"][1][0],
           "Shadow contrast + local detail":renders[detail_name][1][0]}
    if "raw_baseline_fill_12" in renders:
        picks["Old stereo + supported fill"]=renders["raw_baseline_fill_12"][1][0]
        picks["Local detail + supported fill"]=renders["shadow_detail_fill_12"][1][0]
    montage(o.out/"Living room - original pixel reconstruction.png",hold[1][1],picks,
            "Late fill is inferred from supported surfaces. Color always comes from source photographs.")


if __name__=="__main__":
    main()
