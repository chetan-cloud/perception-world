"""Test automatic dark-region seeding; no cabinet annotations used for prediction."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_closing, binary_dilation, label, minimum_filter
from scipy.spatial import Delaunay, QhullError

from perception.reconstruction.benchmark import camera_points, fit_similarity, render_depth
from scripts.mipnerf_room_bench import camera_pose, TEST, name, accuracy
from scripts.mipnerf_shadow_ablation import luma, report_group
from scripts.observed_surface_bench import paint, project, splat_rgb


def dark_regions(rgb):
    """Adapt the shadow cutoff to each image, independent of object locations."""
    y=luma(rgb)
    threshold=float(np.clip(np.quantile(y,.43),26,49))
    valid=y <= threshold
    pieces,_=label(binary_closing(valid,structure=np.ones((3,3),bool)))
    return valid,pieces,threshold


def seed_plane(uv,z,rng):
    """Fit a plane in inverse depth; reject weak, collinear or mixed support."""
    if len(z)<28:
        return None
    scale=float(np.median(z))
    target=scale/z
    center=uv.mean(0)
    mat=np.column_stack(((uv-center)/50,np.ones(len(uv))))
    ids=rng.integers(len(z),size=(64,3))
    det=np.abs(np.linalg.det(mat[ids]))
    ids=ids[det>.012]
    if not len(ids): return None
    fit=np.linalg.solve(mat[ids],target[ids,None]).squeeze(2)
    delta=np.abs(mat@fit.T-target[:,None])
    count=(delta<.012).sum(0)
    best=np.argmax(count)
    keep=delta[:,best]<.012
    if keep.sum()<max(25,.50*len(z)): return None
    mat_keep=mat[keep]
    fit=np.linalg.lstsq(mat_keep,target[keep],rcond=None)[0]
    if np.median(abs(mat_keep@fit-target[keep]))>.007: return None
    try:
        hull=Delaunay(uv[keep])
    except QhullError:
        return None
    if np.ptp(uv[keep],axis=0).min()<17: return None
    return lambda pixels: (hull.find_simplex(pixels)>=0,
                           np.column_stack(((pixels-center)/50,np.ones(len(pixels))))@fit/scale)


def auto_seed(points,images,poses,k):
    if not 2<=len(images)<=5 or len(images)!=len(poses):
        raise ValueError("Use two to five posed input photos")
    shape=images[0].shape[:2]; h,w=shape
    depths=[render_depth(points,c,k,shape) for c in poses]
    wider=[minimum_filter(d,size=3,mode="constant",cval=np.inf) for d in depths]
    regions=[dark_regions(x) for x in images]
    rng=np.random.default_rng(180)
    proposals=[]; colors=[]; stats=[]
    for i,(img,cam,depth) in enumerate(zip(images,poses,depths)):
        dark,component,cut=regions[i]
        trusted=np.isfinite(depth)
        empty=dark&~np.isfinite(wider[i])
        chosen=np.zeros(shape,np.float32)
        for y in range(0,h,48):
            for x in range(0,w,48):
                bx,by=max(0,x-16),max(0,y-16)
                sl=np.s_[by:min(h,y+64),bx:min(w,x+64)]
                unseen=empty[sl]
                comps=component[sl]
                if unseen.sum()<45: continue
                lab,cnt=np.unique(comps[unseen],return_counts=True)
                for j in np.argsort(cnt)[-3:]:
                    if lab[j]==0 or cnt[j]<45: continue
                    patch=comps==lab[j]
                    nearby=binary_dilation(patch,iterations=3)
                    iy,ix=np.where(trusted[sl]&nearby)
                    if len(ix)>250:
                        p=rng.choice(len(ix),250,replace=False)
                        ix,iy=ix[p],iy[p]
                    delta=np.array([bx,by])
                    rule=seed_plane(np.c_[ix,iy]+delta,depth[iy+by,ix+bx],rng)
                    if rule is None: continue
                    cy,cx=np.where(unseen&patch)
                    fits,invz=rule(np.c_[cx,cy]+delta)
                    accept=fits&(invz>0)&(invz>.72/np.median(depth[iy+by,ix+bx]))
                    r,c=cy[accept]+by,cx[accept]+bx
                    free=chosen[r,c]==0
                    chosen[r[free],c[free]]=1/invz[accept][free]
        y,x=np.where(chosen>0)
        z=chosen[y,x]
        if not len(z):
            proposals.append(np.empty((0,3))); colors.append(np.empty((0,3),dtype=np.uint8))
            stats.append(dict(dark_cutoff=cut,proposed=0,accepted=0))
            continue
        local=camera_points(x,y,z,k)
        world=local@cam[:3,:3].T+cam[:3,3]
        color=img[y,x]
        votes=np.zeros(len(z),int); veto=np.zeros(len(z),bool)
        for j,other in enumerate(poses):
            if j==i or np.linalg.norm(other[:3,3]-cam[:3,3])<.01*np.median(z): continue
            idx,uv,z2=project(world,other,k,shape)
            u,v=uv.T
            ds=wider[j][v,u]
            dark_j=regions[j][0][v,u]
            similar=np.abs(images[j][v,u].astype(float)-color[idx]).mean(1)<=16
            # Allow empty rays or a nearby depth; nearer surfaces hide the proposal.
            visible=~np.isfinite(ds)|(abs(ds-z2)<.022*z2)
            votes[idx]+=dark_j&similar&visible
            veto[idx]|=np.isfinite(ds)&(z2<.97*ds)
        ok=(votes>=2)&~veto
        proposals.append(world[ok]);colors.append(color[ok])
        stats.append(dict(dark_cutoff=cut, proposed=len(z), accepted=int(ok.sum())))
    xyz=np.concatenate(proposals);c=np.concatenate(colors)
    if not len(xyz): return xyz,c,stats
    # Deterministic sub-pixel voxel deduplication at the photographed scene scale.
    scale=np.median([np.median(d[np.isfinite(d)]) for d in depths])
    _,ix=np.unique(np.floor(xyz/(.00075*scale)),axis=0,return_index=True)
    return xyz[ix],c[ix],stats


def render_card(path, input_img, inp_dark, prev, fill, preview_mask, crop):
    card=Image.new("RGB",(1410,945),(13,18,24));d=ImageDraw.Draw(card)
    title=ImageFont.truetype("DejaVuSans.ttf",33)
    body=ImageFont.truetype("DejaVuSans.ttf",21)
    d.text((16,12),"Automatic dark-region seeding",fill="white",font=title)
    d.text((16,55),"Darkness proposes where to look. Multi-view geometry determines where points go.",
           fill=(184,205,218),font=body)
    hint=input_img.copy()
    hint[inp_dark]=np.uint8(.45*hint[inp_dark]+.55*np.array([58,235,222]))
    arr=[input_img,hint,prev,fill,preview_mask]
    captions=["One of five inputs","Automatically detected dark pixels",
              "Previous shadow pass","Automatic fill · no manual outline","Teal · new samples only"]
    for j,(txt,rgb) in enumerate(zip(captions,arr)):
        if j<2:
            x=16+j*690;y=100; size=(674,382)
            im=Image.fromarray(rgb)
        else:
            x=16+(j-2)*465;y=514;size=(447,389)
            im=Image.fromarray(rgb).crop(crop)
        d.text((x,y),txt,fill="white",font=body)
        w,h=im.size; s=min(size[0]/w,size[1]/h)
        im=im.resize((round(w*s),round(h*s)),Image.Resampling.BICUBIC)
        card.paste(im,(x,y+31))
    card.save(path)


def main():
    import pycolmap as c
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path);p.add_argument("baseline",type=Path)
    p.add_argument("shadow",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True)
    with np.load(a.baseline/"geometry.npz",allow_pickle=False) as f, np.load(a.shadow,allow_pickle=False) as sh:
        points=np.concatenate((f['points'],f['fill'],sh['points']))
        colors=np.concatenate((f['colors'],f['fill_colors'],sh['colors']))
        poses,k,names=(f[key] for key in ('poses','intrinsics','image_names'))
    rgbs=[np.array(Image.open(a.baseline/"input_rgb"/n).convert("RGB")) for n in names]
    xyz,cols,stats=auto_seed(points,rgbs,poses,k)
    np.savez_compressed(a.out/"auto-dark.npz",points=xyz,colors=cols)
    # Open withheld views only after saving automatic geometry.
    reference=c.Reconstruction(a.raw)
    centers=np.stack([camera_pose(reference.find_image_with_name(n)) for n in names])[:,:3,3]
    s,r,t,_=fit_similarity(poses[:,:3,3],centers)
    cameras={}
    for v in TEST:
        img=reference.find_image_with_name(name(v));cam=camera_pose(img)
        actual=np.array(Image.open(a.raw/name(v)).convert("RGB"))
        shape=actual.shape[:2]
        dark=luma(actual)<45
        truth=render_depth(np.array([reference.points3D[j.point3D_id].xyz for j in img.points2D
                                     if j.has_point3D()]),cam,k,shape)
        rb,zb=paint(points@r.T*s+t,colors,cam,k,shape)
        rn,zn=paint(xyz@r.T*s+t,cols,cam,k,shape)
        db,dn=(minimum_filter(z,size=3,mode="constant",cval=np.inf) for z in (zb,zn))
        merged=np.where(np.isfinite(db),db,dn)
        cf={}
        for label,z in (("baseline",db),("auto",merged)):
            _,agree=accuracy(z,truth)
            cf[label]={"all":report_group(np.ones(shape,bool),truth,z,agree),
                       "dark":report_group(dark,truth,z,agree)}
        cameras[str(v)]=cf
        if v==TEST[1]:
            missing=~np.isfinite(db)&np.isfinite(dn)
            rgb0=splat_rgb(rb,zb);rgb1=np.where(missing[:,:,None],splat_rgb(rn,zn),rgb0)
            colored=(.38*rgb0).astype(np.uint8);colored[missing]=(61,236,221)
            # Crop is presentation only. It does not feed detection, depth, color or metrics.
            render_card(a.out/"Living room - automatic dark fill.png",rgbs[2],dark_regions(rgbs[2])[0],
                        rgb0,rgb1,colored,(414,125,640,348))
    agg={label:{g:{m:sum(v[label][g][m] for v in cameras.values()) for m in next(iter(cameras.values()))[label][g]}
                for g in ("all","dark")} for label in ("baseline","auto")}
    result=dict(automatic_points=len(xyz),counts_by_input=stats,by_view=cameras,aggregate=agg)
    (a.out/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
