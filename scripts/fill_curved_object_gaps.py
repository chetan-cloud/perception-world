"""Propose curvature-preserving, instance-bounded hole fill using only the five input photos."""
import argparse
import json
from pathlib import Path

import numpy as np
import struct
from PIL import Image, ImageDraw
from scipy.ndimage import binary_closing, distance_transform_edt, minimum_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from perception.reconstruction.benchmark import camera_points, fit_similarity, render_depth
from scripts.mipnerf_object_mesh import sample_mesh
from scripts.mipnerf_room_bench import accuracy
from scripts.observed_surface_bench import project


def fit_local_surface(xy, depth_image, candidates, radius):
    # Straight lines in a camera model are linear in inverse depth; a small
    # quadratic term allows existing curvature rather than flattening it.
    tree=cKDTree(xy)
    n=30
    dist,ii=tree.query(candidates,k=n)
    near=dist[:,0] <= .72*radius
    vals=depth_image[xy[:,1],xy[:,0]]
    dr=(xy[ii]-candidates[:,None,:])/radius
    x,y=dr.transpose(2,0,1)
    A=np.stack((np.ones_like(x),x,y,x*x,x*y,y*y),axis=-1)
    inv=1./vals[ii]
    w=np.exp(-2*(dist/radius)**2)
    # Two-stage robust rejection keeps a side seam from biasing a cushion fit.
    for _ in range(2):
        Aw=A*w[...,None]
        lhs=A.transpose(0,2,1)@Aw
        lhs+=np.diag([1e-7,.0005,.0005,.01,.01,.01])[None]
        beta=np.linalg.solve(lhs,((Aw.transpose(0,2,1)@inv[...,None])))
        fitted=(A@beta)[...,0]
        residual=(fitted-inv)/inv
        w*=np.minimum(1,.014/np.maximum(np.abs(residual),1e-8))
    support=(dist<=radius)&(np.abs(residual)<.027)&(w>.08)
    keep=near&(support.sum(1)>=12)&(np.ptp(inv,axis=1)/np.median(inv,axis=1)<.15)
    keep&=np.logical_and.reduce(((support&(x<-.04)).any(1),(support&(x>.04)).any(1),
                               (support&(y<-.04)).any(1),(support&(y>.04)).any(1)))
    est=1/beta[:,0,0]
    keep &= np.isfinite(est)&(est>0)
    return candidates[keep],est[keep]


def read_reference(root, requested):
    """Read only selected sparse tracks from standard COLMAP binaries."""
    images={}
    ids=set()
    with (root/'images.bin').open('rb') as f:
        for _ in range(struct.unpack('<Q',f.read(8))[0]):
            header=struct.unpack('<i7di',f.read(64))
            name=bytearray()
            while (ch:=f.read(1))!=b'\x00':
                if not ch:raise ValueError('Unexpected image record end')
                name.extend(ch)
            name=name.decode()
            count=struct.unpack('<Q',f.read(8))[0]
            if name not in requested:
                f.seek(24*count,1)
                continue
            tr=np.frombuffer(f.read(24*count),dtype=[('xy','<f8',(2,)),('idx','<i8')])['idx']
            tr=tr[tr>=0];ids.update(tr.tolist())
            rot=Rotation.from_quat([*header[2:5],header[1]]).as_matrix()
            pose=np.eye(4);pose[:3,:3]=rot.T;pose[:3,3]=-rot.T@np.array(header[5:8])
            images[name]=(pose,tr)
    points={}
    with (root/'points3D.bin').open('rb') as f:
        for _ in range(struct.unpack('<Q',f.read(8))[0]):
            q,x,y,z,_,_,_,_,n=struct.unpack('<QdddBBBdQ',f.read(51))
            f.seek(8*n,1)
            if q in ids:points[q]=(x,y,z)
    return {n:(p,np.array([points[int(i)] for i in t if int(i) in points])) for n,(p,t) in images.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('room',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--radius',type=int,default=14)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    room=a.room; root=room/'object-mesh-final'; gen=room/'generation'
    report=json.loads((root/'report.json').read_text())
    obj=max((row for row in report['mesh_instances'] if row['label']=='chair'),key=lambda row:row['triangles'])
    mv=obj['id']; grouped={2:mv}
    grouped.update({r['input_view']:r['matched_instance'] for r in report['links'] if r['anchor_id']==mv})
    with np.load(room/'verified/geometry.npz') as f:
        poses,k,names=(f[x] for x in ('poses','intrinsics','image_names')); cloud=np.r_[f['points'],f['fill']]
    with np.load(gen/'ref-cameras.npz') as f: centers,target=f['centers'],f['cam']
    with np.load(gen/'target-meta.npz') as f: holes,known=f['mask'],f['known_rgb']
    with np.load(root/'objects.npz') as f:
        pts,rgb,own,tris=(f[x] for x in ('points','colors','owner','triangles'))
    with np.load(root/'segmented-inputs.npz') as f: masks=f['labels']
    scale,R,t,_=fit_similarity(poses[:,:3,3],centers)
    camera=poses.copy();camera[:,:3,:3]=R@poses[:,:3,:3]; camera[:,:3,3]=poses[:,:3,3]@R.T*scale+t
    cloud=cloud@R.T*scale+t
    chair,_=sample_mesh(pts,rgb,tris[own[tris[:,0]]==mv])
    chair=chair@R.T*scale+t
    h,w=holes.shape
    z=render_depth(chair,target,k,(h,w))
    surface=np.isfinite(z)
    hull=binary_closing(surface,structure=np.ones((19,19),bool))|surface
    yy,xx=np.nonzero(surface)
    qy,qx=np.nonzero(hull&holes)
    uv,dep=fit_local_surface(np.c_[xx,yy],z,np.c_[qx,qy],a.radius)
    world=camera_points(uv[:,0],uv[:,1],dep,k)@target[:3,:3].T+target[:3,3]
    votes=np.full((len(world),len(camera),3),np.nan)
    seen_shape=np.zeros(len(world),int)
    reject=np.zeros(len(world),bool)
    for j,inst in grouped.items():
        tids,coords,d0=project(world,camera[j],k,(h,w));u,v=coords.T
        buf=minimum_filter(render_depth(cloud,camera[j],k,(h,w)),3,mode='constant',cval=np.inf)[v,u]
        inside=masks[j][v,u]==inst
        seen_shape[tids]+=inside
        # Any real closer object can occlude the proposal, but don't let the
        # fill come in front of unrelated visible objects.
        reject[tids] |= ~inside&np.isfinite(buf)&(d0<.97*buf)
        accepts=inside&np.isfinite(buf)&(abs(buf-d0)<=.035*d0)
        pic=np.array(Image.open(room/'verified'/'input_rgb'/names[j]).convert('RGB'))
        votes[tids[accepts],j]=pic[v[accepts],u[accepts]]
    has=~reject&(seen_shape>=2)
    enough=np.isfinite(votes[:,:,0]).sum(1)>=2
    found=np.flatnonzero(has&enough)
    sub=votes[found]
    if len(sub):
        med=np.nanmedian(sub,axis=1)
        agree=(np.sqrt(np.nansum((sub-med[:,None])**2,axis=2)).max(1)<60)
        found=found[agree]; med=med[agree].round().clip(0,255).astype('u1')
    else:med=np.empty((0,3),dtype='u1')
    np.savez_compressed(a.out/'curved-chair.npz',points=world[found],colors=med)
    # Independent calibration comparison; don't use the real withheld photo
    # to choose the synthetic points or the allowed region above.
    compared={}
    ref=read_reference(room/'raw',{'DSCF4668.JPG','DSCF4671.JPG','DSCF4674.JPG'})
    assert len(ref)==3
    for nm,(vc,eval_points) in ref.items():
        truth=render_depth(eval_points,vc,k,(h,w))
        final=minimum_filter(render_depth(world[found],vc,k,(h,w)),3,mode='constant',cval=np.inf)
        orig=minimum_filter(render_depth(cloud,vc,k,(h,w)),3,mode='constant',cval=np.inf)
        selected=~np.isfinite(orig)&np.isfinite(final)
        tr,acc=accuracy(final,truth)
        compared[nm]=dict(new=int(selected.sum()),checkable=int((selected&tr).sum()),agree=int((selected&acc).sum()))
    out=dict(instance=obj['label'],radius=a.radius,hypothesis=int(len(world)),silhouette_guarded=int(has.sum()),
             real_color_consensus=int(len(found)),per_holdout=compared,
             unknown_appearance=int((has&~enough).sum()))
    (a.out/'report.json').write_text(json.dumps(out,indent=2)+'\n')
    inspect=known.copy()
    up=uv[has]
    inspect[up[:,1],up[:,0]]=(255,0,220)
    uf=uv[found]
    inspect[uf[:,1],uf[:,0]]=med
    ys,xs=np.where(surface)
    if len(ys):
        x0=max(0,int(xs.min()-15));x1=min(w,int(xs.max()+16))
        y0=max(0,int(ys.min()-15));y1=min(h,int(ys.max()+16))
        c=np.s_[y0:y1,x0:x1]
        promoted=np.zeros(len(world),bool);promoted[found]=True
        hypothetical=has&~promoted
        stage=inspect.copy()
        uvh=uv[hypothetical]
        stage[uvh[:,1],uvh[:,0]]=[255,0,220]
        Image.fromarray(stage[c]).save(a.out/'chair-image-target.png')
        np.savez_compressed(a.out/'chair-inferred-candidates.npz',points=world[hypothetical],
            pixels=uvh,crop=np.array([x0,y0,x1,y1]))
        out_im=Image.new('RGB',(2*(x1-x0)+30,y1-y0+42),(17,24,32))
        draw=ImageDraw.Draw(out_im)
        for j,(label,im) in enumerate((('Before',known),('Photo-colored fill; magenta = still unverified',inspect))):
            x=10+j*(x1-x0+10);draw.text((x,10),label,fill='white');out_im.paste(Image.fromarray(im[c]),(x,32))
        out_im.save(a.out/'preview.ppm')
    print(json.dumps(out,indent=2))


if __name__=='__main__':main()
