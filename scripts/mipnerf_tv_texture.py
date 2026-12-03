"""Targeted proof: photo-texture a planar TV from its visible bezel lines."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import minimum_filter
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from perception.reconstruction.benchmark import fit_similarity, render_depth
from scripts.mipnerf_cabinet_surface import reproject, triangulate
from scripts.mipnerf_room_bench import camera_pose, name
from scripts.observed_surface_bench import paint, project, splat_rgb

# Approximate search hints for the user-selected TV (not fitted lines or colors).
# No held-out frame has a hint.
GUIDES = {
    4667: [((594,13),(563,207)),((563,207),(775,325))],
    4669: [((597,11),(566,171)),((566,171),(775,276))],
    4670: [((646,17),(621,168)),((621,168),(775,257))],
    4673: [((690,5),(665,147)),((665,147),(775,219))],
}


def line(a,b):
    q=np.cross(np.r_[a,1],np.r_[b,1])
    return q / np.linalg.norm(q[:2])


def image_lines(rgb,hints):
    """Find source-image edge segments near the two user-targeted bezel edges."""
    import cv2
    d=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    raw=d.detect(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))[0]
    if raw is None: raise RuntimeError("No source bezel edges found")
    seg=raw.reshape(-1,2,2)
    lengths=np.linalg.norm(seg[:,1]-seg[:,0],axis=1)
    edges=[]
    for a,b in hints:
        target=line(a,b)
        within=np.abs(seg@target[:2]+target[2])
        good=(lengths>22)&(within.max(1)<15)
        key=lengths/(1+.34*within.mean(1))
        if not good.any():
            raise RuntimeError("No source bezel edge near a search hint")
        chosen=seg[np.argmax(np.where(good,key,-1))]
        edges.append(chosen)
    return np.stack(edges)


def fit_plane(poses,k,edges):
    lines=np.array([[line(*seg) for seg in e] for e in edges])
    xy=np.cross(lines[:,0],lines[:,1])
    uv=xy[:,:2]/xy[:,2,None]
    corner=triangulate(uv,poses,k)
    dirs=[]
    for j in (1,0):
        norms=np.einsum("nij,nj->ni",poses[:,:3,:3],lines[:,j]@k)
        dirs.append(np.linalg.svd(norms)[2][-1])
    if dirs[0]@poses[0,:3,0]<0:dirs[0]*=-1
    if dirs[1]@poses[0,:3,1]>0:dirs[1]*=-1
    cross=np.cross(*dirs)
    orth=np.stack((dirs[0],np.cross(cross,dirs[0]),cross),axis=1)
    rot=Rotation.from_matrix(orth).as_rotvec()
    def unpack(v):
        return v[:3],Rotation.from_rotvec(v[3:]).as_matrix()[:,:2]
    def residual(v):
        a,p=unpack(v); errors=[]
        ends=np.stack((a,a+p[:,1]*9,a+p[:,0]*9))
        for cam,e in zip(poses,edges):
            uv,_=reproject(ends,cam,k)
            ll=[line(uv[0],uv[1]),line(uv[0],uv[2])]
            errors.extend(e[j]@ll[j][:2]+ll[j][2] for j in range(2))
        return np.ravel(errors)
    fit=least_squares(residual,np.r_[corner,rot],loss="soft_l1",f_scale=2.,max_nfev=100)
    residual_px=abs(residual(fit.x))
    if not fit.success or np.median(residual_px)>3.0 or residual_px.max()>12.:
        raise ValueError("Physical TV plane not sufficiently constrained")
    return *unpack(fit.x),residual_px


def plane_samples(pos,axes,imgs,poses,k,points,top_pixel):
    h,w=imgs[0].shape[:2]
    normal=np.cross(axes[:,0],axes[:,1])
    k_inv=np.linalg.inv(k)
    def intersect(uv,pose):
        dirs=(np.column_stack((uv,np.ones(len(uv))))@k_inv.T)@pose[:3,:3].T
        z=((pos-pose[:3,3])@normal)/(dirs@normal)
        return pose[:3,3]+dirs*z[:,None]
    top_world=intersect(np.array([top_pixel]),poses[0])[0]
    vmax=float((top_world-pos)@axes[:,1])
    if vmax<2.0: raise ValueError("TV height not constrained by first real view")
    # Start with the actual pixels in the clearest, broadest source view. Do not
    # draw past the limits of that photograph or the physically visible top.
    y,x=np.indices((h,w))
    world=intersect(np.c_[x.ravel(),y.ravel()],poses[0])
    ab=(world-pos)@axes
    source_z=(world-poses[0,:3,3])@poses[0,:3,2]
    valid=(source_z>0)&np.isfinite(ab).all(1)&(ab[:,0]>.04)&(ab[:,1]>.04)&(ab[:,1]<.985*vmax)
    u,v=np.c_[x.ravel(),y.ravel()][valid].T
    pts=world[valid]
    color=imgs[0][v,u]
    votes=np.zeros(len(pts),int);veto=np.zeros(len(pts),bool)
    for j,pose in enumerate(poses):
        idx,uv,z=project(pts,pose,k,(h,w))
        x,y=uv.T
        z0=minimum_filter(render_depth(points,pose,k,(h,w)),size=3,mode="constant",cval=np.inf)[y,x]
        # An observed, closer point occludes this TV texture sample.
        blocked=np.isfinite(z0)&(z0<.95*z)
        if j==0:veto[idx]|=blocked
        votes[idx]+=~blocked
    keep=(votes>=2)&~veto
    pixel_index=np.full((h,w),-1,dtype=np.int64)
    pixel_index[v[keep],u[keep]]=np.arange(keep.sum())
    return pts[keep],color[keep],votes[keep],vmax,grid_triangles(pixel_index)


def grid_triangles(ids):
    """Bridge only adjacent photo pixels with valid projected support."""
    a,b,c,d=ids[:-1,:-1],ids[:-1,1:],ids[1:,:-1],ids[1:,1:]
    tris=np.concatenate((np.stack((a,b,c),axis=-1).reshape(-1,3),
                         np.stack((b,d,c),axis=-1).reshape(-1,3)))
    return tris[np.all(tris>=0,axis=1)]


def main():
    import pycolmap as c
    a=argparse.ArgumentParser(description=__doc__)
    for key in ("raw","baseline","shadow","auto","out"):a.add_argument(key,type=Path)
    o=a.parse_args();o.out.mkdir(parents=True)
    with np.load(o.baseline/"geometry.npz") as f, np.load(o.shadow) as sh, np.load(o.auto) as au:
        cloud=np.concatenate((f["points"],f["fill"],sh["points"],au["points"]))
        rgb=np.concatenate((f["colors"],f["fill_colors"],sh["colors"],au["colors"]))
        poses,k,names=(f[key] for key in ("poses","intrinsics","image_names"))
    selected=[i for i,n in enumerate(names) if int(n[4:8]) in GUIDES]
    rgbs=[np.array(Image.open(o.baseline/"input_rgb"/n).convert("RGB")) for n in names]
    lines=np.stack([image_lines(rgbs[i],GUIDES[int(names[i][4:8])]) for i in selected])
    print("Actual detected lines",lines.tolist(),flush=True)
    center,basis,err=fit_plane(poses[selected],k,lines)
    # The top-left is visible in the broadest input and defines the projected height only.
    patch,colors,support,height,tri=plane_samples(center,basis,rgbs,poses,k,cloud,(594.,11.))
    np.savez_compressed(o.out/"tv-texture.npz",points=patch,colors=colors,
                        origin=center,axes=basis,source_view_count=support,triangles=tri)
    ref=c.Reconstruction(o.raw)
    target=np.stack([camera_pose(ref.find_image_with_name(n)) for n in names])
    sc,r,t,_=fit_similarity(poses[:,:3,3],target[:,:3,3])
    pairs=[]; rows=[]
    for i in (4668,4671,4674):
        im=ref.find_image_with_name(name(i)); cam=camera_pose(im)
        actual=np.array(Image.open(o.raw/name(i)).convert("RGB")); shape=actual.shape[:2]
        rb,db=paint(cloud@r.T*sc+t,rgb,cam,k,shape)
        rp,dp=paint(patch@r.T*sc+t,colors,cam,k,shape)
        z=np.stack([minimum_filter(v,size=3,mode="constant",cval=np.inf) for v in (db,dp)])
        # Existing samples are retained throughout, even where the flat screen is uncertain.
        keep=np.isfinite(z[0]); filled=~keep&np.isfinite(z[1])
        before=splat_rgb(rb,db)
        after=np.where(filled[:,:,None],splat_rgb(rp,dp),before)
        debug=(.34*before).astype(np.uint8);debug[filled]=(62,235,222)
        c2,_=reproject((center@r.T*sc+t)[None],cam,k)
        x,y=c2[0]
        crop=(max(0,int(x)-30),0,779,min(shape[0],int(y)+115))
        if i!=4668:pairs.append(([actual,before,after,debug],crop))
        reference=render_depth(np.array([ref.points3D[p.point3D_id].xyz for p in im.points2D
                                  if p.has_point3D()]),cam,k,shape)
        new_ref=filled&np.isfinite(reference)
        rows.append(dict(view=name(i),new_rendered_pixels=int(filled.sum()),
                         new_sparse_pixels=int(new_ref.sum()),
                         new_agree=int((abs(z[1][new_ref]-reference[new_ref])<=.02*reference[new_ref]).sum())))
    out=dict(source_median_line_error_px=float(np.median(err)),
             max_line_error_px=float(np.max(err)),photo_samples=len(patch),triangles=len(tri),
             construction="photo-backed planar screen, gap-only",withheld=rows)
    (o.out/"report.json").write_text(json.dumps(out,indent=2)+"\n")
    card=Image.new("RGB",(1370,1130),(13,18,24));d=ImageDraw.Draw(card)
    head=ImageFont.truetype("DejaVuSans.ttf",32);small=ImageFont.truetype("DejaVuSans.ttf",20)
    d.text((17,14),"TV screen · real photo pixels on a fitted plane",font=head,fill="white")
    d.text((17,55),"Two withheld camera angles. Only the observed front surface gets texture.",font=small,fill=(184,205,218))
    for row,(imgs,crop) in enumerate(pairs):
        for j,(title,im) in enumerate(zip(("Withheld photo","Previous version","Photo-backed screen","Teal: newly covered"),imgs)):
            x=17+337*j;y=103+499*row
            d.text((x,y),title,font=small,fill="white")
            v=Image.fromarray(im).crop(crop)
            s=min(320/v.width,458/v.height)
            card.paste(v.resize((int(s*v.width),int(s*v.height)),Image.Resampling.BICUBIC),(x,y+30))
    card.save(o.out/"Living room - TV opacity test.png")
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
