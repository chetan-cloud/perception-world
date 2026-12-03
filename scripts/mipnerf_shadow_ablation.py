"""Compare shadow-boosted stereo against the same living-room poses and inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import minimum_filter

from perception.reconstruction.benchmark import fit_similarity, render_depth
from scripts.mipnerf_room_bench import TEST, accuracy, camera_pose, name, shape_k
from scripts.observed_surface_bench import complete, paint, project, splat_rgb
from scripts.whole_rgb_baseline import dense_reconstruct


def luma(rgb):
    return np.asarray(rgb) @ np.array([.2126,.7152,.0722])


def report_group(mask, ref, z, agree):
    support = mask & np.isfinite(ref)
    n = int(support.sum())
    projected = mask & np.isfinite(z)
    return dict(image_pixels=int(mask.sum()), render_hits=int(projected.sum()),
                sparse_reference_pixels=n, depth_agree=int((agree&support).sum()),
                depth_behind_or_in_front=int((projected&support&~agree).sum()))


def add_only_dark(original, candidate, color, input_rgb, poses, k):
    """Select supported dark gaps without erasing existing geometry."""
    dark = luma(color) < 45
    candidate, color = candidate[dark], color[dark]
    votes=np.zeros(len(candidate), dtype=np.uint8)
    veto=np.zeros(len(candidate), dtype=bool)
    for view,cam in zip(input_rgb,poses):
        shape=view.shape[:2]
        base=render_depth(original,cam,k,shape)
        # Respect the footprint a renderer can already show.
        base=minimum_filter(base,size=3,mode="constant",cval=np.inf)
        idx, uv, z=project(candidate,cam,k,shape)
        u,v=uv.T
        old=base[v,u]
        usable=luma(view[v,u])<45
        agrees_rgb=np.abs(view[v,u].astype(float)-color[idx]).mean(1)<=17
        votes[idx] += ~np.isfinite(old) & usable & agrees_rgb
        veto[idx] |= np.isfinite(old) & (z < .97*old)
    keep=(votes>=2)&~veto
    return candidate[keep],color[keep]


def render_card(path, photo, original, z0, lifted, z1, row):
    # Only paint colors where there are actual projected points.
    light = (np.sqrt(original/255)*255).astype(np.uint8)
    signal = np.where(np.isfinite(z0)[:,:,None], light, np.array([41,54,65],dtype=np.uint8))
    cc0, cc1 = tuple(splat_rgb(c,z) for c,z in ((original,z0),(lifted,z1)))
    h,w=photo.shape[:2]
    card=Image.new("RGB",(w*2+48,h*2+155),(14,17,24))
    d=ImageDraw.Draw(card)
    title=ImageFont.truetype("DejaVuSans.ttf",31)
    body=ImageFont.truetype("DejaVuSans.ttf",20)
    d.text((16,14),"Where did the dark surfaces go?",fill="white",font=title)
    d.text((16,54),f"Depth agreement on dark reference pixels: {row[0]:.1%} → {row[1]:.1%}",
           fill=(192,207,226),font=body)
    panels = [photo,signal,cc0,cc1]
    labels=["Withheld camera photo","Original points brightened; blue-gray = no point",
            "Original reconstruction","Dark-only additions, original render colors"]
    for i,(rgb,label) in enumerate(zip(panels,labels)):
        x=16+(i%2)*(w+16); y=88+(i//2)*(h+44)
        d.text((x,y),label,fill="white",font=body)
        card.paste(Image.fromarray(rgb),(x,y+29))
    card.save(path)


def main():
    import pycolmap as c
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("baseline",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--reuse",type=Path,help="Use already computed shadow-matching geometry")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    with np.load(args.baseline/"geometry.npz",allow_pickle=False) as g:
        points, colors, fills, colors_f, poses, k, names = (
            g[key] for key in ("points","colors","fill","fill_colors","poses","intrinsics","image_names"))
    rgb=[np.array(Image.open(args.baseline/"input_rgb"/n).convert("RGB")) for n in names]
    h,w=rgb[0].shape[:2]
    sparse = np.array([p.xyz for p in c.Reconstruction(args.baseline/"sfm"/"0").points3D.values()])
    z=(sparse-poses[0,:3,3])@poses[0,:3,2]
    bounds=np.percentile(z[z>0],[5,97])*[.78,1.27]
    ws,hs=w//2,h//2
    small=[np.asarray(Image.fromarray(f).resize((ws,hs),Image.Resampling.LANCZOS)) for f in rgb]
    # sqrt luminance for matching only. Pose, thresholds and point budget stay fixed.
    if args.reuse:
        with np.load(args.reuse,allow_pickle=False) as cached:
            altered,colors_a,altered_f,colors_af=(cached[k] for k in ("points","colors","fill","fill_colors"))
    else:
        altered,colors_a,_=dense_reconstruct(small,poses,shape_k(k,ws/w,hs/h),bounds,matching_gamma=.5)
        altered_f,colors_af,_=complete(altered,poses,rgb,k)
        np.savez_compressed(args.out/"shadow-variant.npz",points=altered,colors=colors_a,
                            fill=altered_f,fill_colors=colors_af)
    original=np.concatenate((points,fills))
    original_color=np.concatenate((colors,colors_f))
    lifted=np.concatenate((altered,altered_f))
    lifted_color=np.concatenate((colors_a,colors_af))
    dark_xyz,dark_rgb=add_only_dark(original,lifted,lifted_color,rgb,poses,k)
    setups=[(original,original_color),(lifted,lifted_color),
            (np.concatenate((original,dark_xyz)),np.concatenate((original_color,dark_rgb)))]
    np.savez_compressed(args.out/"dark-additions.npz",points=dark_xyz,colors=dark_rgb)
    variants=("baseline","lift","dark_only")
    ref=c.Reconstruction(args.raw)
    assigned=np.stack([camera_pose(ref.find_image_with_name(n)) for n in names])
    s,r,t,_=fit_similarity(poses[:,:3,3],assigned[:,:3,3])
    projected=[(p@r.T*s+t,col) for p,col in setups]
    data={}
    for item in TEST:
        im=ref.find_image_with_name(name(item))
        cam=camera_pose(im)
        photo=np.asarray(Image.open(args.raw/name(item)).convert("RGB"))
        level=luma(photo)
        truth=render_depth(np.array([ref.points3D[j.point3D_id].xyz for j in im.points2D
                                     if j.has_point3D()]),cam,k,(h,w))
        groups=dict(all=np.ones_like(level,bool),dark=level<45,
                    middle=(level>=45)&(level<115),bright=level>=115)
        if item==TEST[1]:
            # Inspection-only box over the plainly visible dark cabinet face, not for selection or scoring.
            roi=np.zeros_like(level,bool)
            roi[169:263,492:550]=True
            groups["cabinet_box"]=roi
        data[item]={}
        for j,(variant,(pp,cc)) in enumerate(zip(variants,projected)):
            rendered,zr=paint(pp,cc,cam,k,(h,w))
            z3=minimum_filter(zr,size=3,mode="constant",cval=np.inf)
            _,agree=accuracy(z3,truth)
            data[item][variant]={group:report_group(mask,truth,z3,agree) for group,mask in groups.items()}
            if item==TEST[1]:
                if j==0:
                    before,zb=rendered,zr
                elif j==2:
                    example=(photo,before,zb,rendered,zr)
    flat={}
    for variant in variants:
        flat[variant]={}
        for group in ("all","dark","middle","bright"):
            rows=[d[variant][group] for d in data.values()]
            flat[variant][group]={m:sum(d[m] for d in rows) for m in rows[0]}
    result=dict(by_image=data,aggregates=flat,raw_counts=[len(points),len(altered)],
                fill_counts=[len(fills),len(altered_f)],dark_only_additions=len(dark_xyz))
    (args.out/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    ratio=tuple(flat[k]["dark"]["depth_agree"]/flat[k]["dark"]["sparse_reference_pixels"]
                for k in ("baseline","dark_only"))
    render_card(args.out/"Living room - dark surface test.png",*example,ratio)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
