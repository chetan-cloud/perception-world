"""Manually guided, multi-photo completion of the cabinet's three visible faces."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import minimum_filter
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from perception.reconstruction.benchmark import fit_similarity, render_depth
from scripts.mipnerf_room_bench import camera_pose, name
from scripts.observed_surface_bench import paint, splat_rgb

# In input photos only: L top, rear top, far-right top, near top seam,
# L foot, near foot, right foot. Coordinates marked on the pixel grid.
CORNERS = {
    4667: [(420,191),(474,187),(538,213),(476,222),(416,299),(474,331),(520,323)],
    4669: [(423,151),(475,148),(537,179),(478,186),(420,255),(470,294),(520,285)],
    4670: [(467,147),(522,143),(578,173),(520,179),(466,247),(514,287),(570,278)],
    4673: [(512,111),(562,108),(612,144),(552,146),(509,220),(542,255),(599,248)],
}
UNIT=np.array([[-1,0,0],[-1,1,0],[0,1,0],[0,0,0],[-1,0,1],[0,0,1],[0,1,1]])
FACES=((0,1,2,3),(3,0,4,5),(3,2,6,5))


def reproject(world, pose, k):
    cam=(world-pose[:3,3])@pose[:3,:3]
    p=cam@k.T
    return p[:,:2]/p[:,2,None],cam[:,2]


def triangulate(pixels, poses, k):
    rays=np.concatenate((pixels,np.ones((len(poses),1))),axis=1)@np.linalg.inv(k).T
    dirs=np.einsum('nij,nj->ni',poses[:,:3,:3],rays)
    dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
    mat=np.eye(3)-dirs[:,:,None]*dirs[:,None,:]
    return np.linalg.lstsq(mat.sum(0),np.einsum('nij,nj->i',mat,poses[:,:3,3]),rcond=None)[0]


def fit_box(poses,k,uv):
    pts=np.stack([triangulate(uv[:,i],poses,k) for i in range(7)])
    vec=np.stack((pts[3]-pts[0],pts[2]-pts[3],pts[5]-pts[3]),axis=1)
    # Three orthogonal axes. Flip the convention if the observed axis layout is left-handed.
    u,_,v=np.linalg.svd(vec/np.linalg.norm(vec,axis=0))
    mirrored=np.linalg.det(u@v)<0
    reflect=np.diag([1,1,-1]) if mirrored else np.eye(3)
    orientation=u@v@reflect
    start=np.r_[pts[3],Rotation.from_matrix(orientation).as_rotvec(),np.log(np.linalg.norm(vec,axis=0))]
    def model(x):
        return x[:3]+(UNIT*np.exp(x[6:9]))@reflect@Rotation.from_rotvec(x[3:6]).as_matrix().T
    def residual(x):
        vertices=model(x)
        return (np.stack([reproject(vertices,p,k)[0] for p in poses])-uv).ravel()
    opt=least_squares(residual,start,loss="soft_l1",f_scale=2.,max_nfev=200)
    v=model(opt.x)
    errors=np.linalg.norm(residual(opt.x).reshape(-1,2),axis=1)
    if not opt.success or np.median(errors)>4 or np.max(errors)>12:
        raise RuntimeError(f"Unreliable manual alignment, errors={errors.tolist()}")
    return v,errors.reshape(len(poses),7)


def make_faces(vertices, poses, rgb, k, base):
    """Texture each visible face from its clearest input, guarding known occluders."""
    h,w=rgb[0].shape[:2]
    buffers=[minimum_filter(render_depth(base,p,k,(h,w)),size=3,mode="constant",cval=np.inf)
             for p in poses]
    result=[]; face_colors=[]; face_ids=[]; mesh=[]; mesh_faces=[]
    offsets=0
    for i,quad in enumerate(FACES):
        v=vertices[list(quad)]
        normal=np.cross(v[1]-v[0],v[3]-v[0])
        center=v.mean(0)
        if normal@(center-vertices.mean(0)) < 0:
            normal=-normal
        normal/=np.linalg.norm(normal)
        nu,nv=(160,180)
        vv,uu=np.meshgrid(np.linspace(.006,.994,nv),np.linspace(.006,.994,nu),indexing="ij")
        pts=v[0]+uu.reshape(-1,1)*(v[1]-v[0])+vv.reshape(-1,1)*(v[3]-v[0])
        weights=np.zeros(len(pts))
        colors=np.zeros((len(pts),3))
        for pose,photo,buf in zip(poses,rgb,buffers):
            face_view=(pose[:3,3]-center)
            cos=(face_view@normal)/np.linalg.norm(face_view)
            if cos<.12:
                continue
            uv,z=reproject(pts,pose,k)
            xy=np.rint(uv).astype(int)
            active=(z>0)&(xy[:,0]>=2)&(xy[:,0]<w-2)&(xy[:,1]>=2)&(xy[:,1]<h-2)
            ind=np.flatnonzero(active)
            x,y=xy[ind].T
            old=buf[y,x]
            if i!=0:
                # Reject bright pixels that belong to the floor, reflected wires or background.
                c=photo[y,x]
                safe=(c@np.array([.2126,.7152,.0722]))<64
            else:
                safe=np.ones(len(ind),bool)
            keep=safe&(~np.isfinite(old)|(z[ind]<old*1.035))
            ind=ind[keep];x=x[keep];y=y[keep]
            invdist=cos**3
            colors[ind]+=invdist*photo[y,x]
            weights[ind]+=invdist
        valid=weights>0
        col=np.uint8(np.clip(colors/np.maximum(weights[:,None],1e-9),0,255))
        result.append(pts[valid]);face_colors.append(col[valid]);face_ids.append(np.full(valid.sum(),i))
        # Keep real triangles only when all three vertices have real RGB observations.
        yy,xx=np.indices((nv-1,nu-1)); a=(yy*nu+xx).ravel()
        f=np.concatenate([np.stack((a,a+1,a+nu),axis=1),
                          np.stack((a+1,a+nu+1,a+nu),axis=1)])
        f=f[np.all(valid[f],axis=1)]
        mesh.append(np.column_stack((pts,col)))
        mesh_faces.append(f+offsets)
        offsets+=len(pts)
    return (np.concatenate(result),np.concatenate(face_colors),np.concatenate(face_ids),
            np.concatenate(mesh),np.concatenate(mesh_faces))


def preview(path, pairs):
    layout=Image.new("RGB",(1456,1160),(13,18,24));d=ImageDraw.Draw(layout)
    h=ImageFont.truetype("DejaVuSans.ttf",34)
    b=ImageFont.truetype("DejaVuSans.ttf",22)
    d.text((14,12),"Dark cabinet · bounded surface fill",font=h,fill="white")
    d.text((14,57),"Three captured faces only. The camera views below were withheld.",font=b,fill=(184,205,218))
    for row, (frames,crop) in enumerate(pairs):
        for j,(label,im) in enumerate(zip(("Actual withheld photo","Previous shadow pass","Surface fill (gaps only)"),frames)):
            x=14+480*j;y=106+515*row
            d.text((x,y),label,font=b,fill="white")
            view=Image.fromarray(im).crop(crop)
            view.thumbnail((466,466),Image.Resampling.BICUBIC)
            # enlarge the small cabinet crop for inspection
            ratio=min(466/view.width,466/view.height)
            view=view.resize((round(view.width*ratio),round(view.height*ratio)),Image.Resampling.BICUBIC)
            layout.paste(view,(x,y+34))
    layout.save(path)


def main():
    import pycolmap as c
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path);p.add_argument("baseline",type=Path)
    p.add_argument("shadow",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True)
    with np.load(a.baseline/"geometry.npz",allow_pickle=False) as f:
        raw,fill,raw_c,fill_c,poses,k,names=[f[j] for j in
            ("points","fill","colors","fill_colors","poses","intrinsics","image_names")]
    with np.load(a.shadow,allow_pickle=False) as f:
        base=np.concatenate((raw,fill,f["points"]))
        base_c=np.concatenate((raw_c,fill_c,f["colors"]))
    sel=[i for i,n in enumerate(names) if int(n[4:8]) in CORNERS]
    obs=np.asarray([CORNERS[int(names[i][4:8])] for i in sel],float)
    fit,err=fit_box(poses[sel],k,obs)
    frames=[np.asarray(Image.open(a.baseline/"input_rgb"/n).convert("RGB")) for n in names]
    surface,colors,faceid,mesh,tri=make_faces(fit,poses,frames,k,base)
    np.savez_compressed(a.out/"cabinet-completion.npz",points=surface,colors=colors,
                        fit_corners=fit,faces=faceid,mesh=mesh,triangles=tri)
    # Held-out images and published reference are read only after fit and texture are saved.
    ref=c.Reconstruction(a.raw)
    rp=np.stack([camera_pose(ref.find_image_with_name(n)) for n in names])
    scale,r,t,_=fit_similarity(poses[:,:3,3],rp[:,:3,3])
    clouds=[(base,base_c),(np.concatenate((base,surface)),np.concatenate((base_c,colors)))]
    pairs=[]; decisions=[]
    for i in [4671,4674]:
        img=ref.find_image_with_name(name(i));p=camera_pose(img)
        actual=np.array(Image.open(a.raw/name(i)).convert("RGB"));shape=actual.shape[:2]
        base_rd,new_rd=[paint(pp@r.T*scale+t,cc,p,k,shape) for pp,cc in clouds]
        surface_rd=paint(surface@r.T*scale+t,colors,p,k,shape)
        verts,_=reproject(fit@r.T*scale+t,p,k)
        crop=(int(verts[:,0].min()-35),int(verts[:,1].min()-35),
              int(verts[:,0].max()+35),int(verts[:,1].max()+35))
        mask=Image.new("1",(shape[1],shape[0]))
        draw=ImageDraw.Draw(mask)
        for q in FACES: draw.polygon([tuple(x) for x in verts[list(q)]],fill=1)
        m=np.asarray(mask)
        pointclouds=[base_rd,new_rd]
        z_eval=[minimum_filter(z,size=3,mode="constant",cval=np.inf) for _,z in (*pointclouds,surface_rd)]
        z_before,z_replace,z_surface=z_eval
        keep=np.isfinite(z_before)
        z_append=np.where(keep,z_before,z_surface)
        previous_rgb=splat_rgb(*base_rd)
        mesh_rgb=splat_rgb(*surface_rd)
        append_rgb=np.where(keep[:,:,None],previous_rgb,mesh_rgb)
        reference=render_depth(np.array([ref.points3D[j.point3D_id].xyz for j in img.points2D
                                         if j.has_point3D()]),p,k,shape)
        ref_ok=m&np.isfinite(reference)
        hits=[]; agree=[]
        for z in (z_before,z_replace,z_append):
            hits.append(int((m&np.isfinite(z)).sum()))
            agree.append(int((np.abs(z[ref_ok]-reference[ref_ok])<=.02*reference[ref_ok]).sum()))
        pairs.append(([actual,previous_rgb,append_rgb],crop))
        decisions.append(dict(image=name(i),cabinet_footprint=int(m.sum()),rendered=hits,
                              reference_count=int(ref_ok.sum()),reference_agree=agree))
    preview(a.out/"Living room - cabinet surface fill.png",pairs)
    out=dict(render_order=["previous","normal_depth_overlay","gap_only"],median_reprojection_px=float(np.median(err)),max_px=float(err.max()),
             per_image_corner_errors_px=err.tolist(),surface_samples=len(surface),
             face_samples=[int((faceid==i).sum()) for i in range(3)],
             triangles=len(tri),withheld=decisions)
    (a.out/"report.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
