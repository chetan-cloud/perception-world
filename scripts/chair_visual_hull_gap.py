"""Estimate a missing chair contour from consistent real-photo silhouettes, not a generated image."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_dilation,minimum_filter
from scipy.spatial import cKDTree
from perception.reconstruction.benchmark import camera_points,fit_similarity,render_depth
from scripts.fill_curved_object_gaps import read_reference
from scripts.mipnerf_object_mesh import sample_mesh
from scripts.mipnerf_room_bench import accuracy
from scripts.observed_surface_bench import project


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('room',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--support',type=int,default=3)
    p.add_argument('--anchor-align',action='store_true')
    p.add_argument('--photo-sweep',action='store_true')
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    room=a.room; mesh=room/'object-mesh-final'; trial=room/'generation'
    details=json.loads((mesh/'report.json').read_text())
    oid=max((o for o in details['mesh_instances'] if o['label']=='chair'),key=lambda o:o['triangles'])['id']
    matches={2:oid}
    matches.update({q['input_view']:q['matched_instance'] for q in details['links'] if q['anchor_id']==oid})
    with np.load(room/'verified/geometry.npz') as f:
        poses,k,names=(f[i] for i in ('poses','intrinsics','image_names'));base=np.r_[f['points'],f['fill']]
    with np.load(mesh/'objects.npz') as f:
        pts,colors,tri,owner=(f[i] for i in ('points','colors','triangles','owner'))
    with np.load(mesh/'segmented-inputs.npz') as f:masks=f['labels']
    with np.load(trial/'target-meta.npz') as f:missing,known=f['mask'],f['known_rgb']
    with np.load(trial/'ref-cameras.npz') as f:centers,target=f['centers'],f['cam']
    s,R,t,_=fit_similarity(poses[:,:3,3],centers)
    cameras=poses.copy();cameras[:,:3,:3]=R@poses[:,:3,:3];cameras[:,:3,3]=poses[:,:3,3]@R.T*s+t
    base=base@R.T*s+t
    p3,_=sample_mesh(pts,colors,tri[owner[tri[:,0]]==oid])
    p3=p3@R.T*s+t
    local=(p3-target[:3,3])@target[:3,:3]
    low,high=np.quantile(local,[.005,.995],axis=0)
    extent=high-low
    # Conservative prior starts from existing 3D footprint. Allow a modest
    # extension for the top silhouette, not an unconstrained hidden backside.
    lo=low-extent*np.array([.035,.20,.11])
    hi=high+extent*np.array([.035,.015,.11])
    axis=[np.linspace(lo[i],hi[i],n) for i,n in enumerate([88,97,61])]
    field=np.stack(np.meshgrid(*axis,indexing='ij'),axis=-1).reshape(-1,3)
    vol=field@target[:3,:3].T+target[:3,3]
    h,w=missing.shape
    counts=np.zeros(len(vol),'u1');conflicts=np.zeros(len(vol),'u1')
    photo_buffers={}
    for j,inst in matches.items():
        a1,uv,d=project(vol,cameras[j],k,(h,w));u,v=uv.T
        expanded=binary_dilation(masks[j]==inst,iterations=2)
        pdepth=minimum_filter(render_depth(base,cameras[j],k,(h,w)),3,mode='constant',cval=np.inf)
        z=pdepth[v,u]
        same=expanded[v,u]
        no_known_occluder=~np.isfinite(z)|(d<=z*1.035)
        counts[a1]+=same&no_known_occluder
        conflicts[a1]+=(~same)&no_known_occluder
        photo_buffers[j]=pdepth
    voxel_keep=(counts>=a.support)&(conflicts==0)
    vol=vol[voxel_keep]
    if len(vol)==0:raise ValueError("No hull with this many silhouette observations.")
    photo_pix,uv,depth=project(vol,target,k,(h,w))
    flat=uv[:,0]+uv[:,1]*w
    score=np.zeros(len(flat),float)
    if a.photo_sweep:
        chair_depth=minimum_filter(render_depth(p3,target,k,(h,w)),3,mode='constant',cval=np.inf)
        sy,sx=np.where(np.isfinite(chair_depth))
        adjacent,jj=cKDTree(np.c_[sx,sy]).query(uv,k=5)
        expected=np.median(chair_depth[sy[jj],sx[jj]],axis=1)
        votes=np.full((len(flat),len(cameras),3),np.nan)
        depth_votes=np.zeros(len(flat))
        for j,inst in matches.items():
            sel,pixel,z0=project(vol[photo_pix],cameras[j],k,(h,w))
            ux,vy=pixel.T
            real=photo_buffers[j][vy,ux]
            seen=(masks[j][vy,ux]==inst)&(~np.isfinite(real)|(z0<=real*1.045))
            pic=np.array(Image.open(room/'verified'/'input_rgb'/names[j]).convert('RGB'))
            votes[sel[seen],j]=pic[vy[seen],ux[seen]]
            depth_votes[sel[seen]]+=np.isfinite(real[seen])&(abs(z0[seen]-real[seen])<=.03*z0[seen])
        n=(np.isfinite(votes[:,:,0])).sum(1)
        avg=np.nansum(votes,axis=1)/np.maximum(n,1)[:,None]
        delta=np.nansum((votes-avg[:,None])**2,axis=(1,2))
        rms=np.sqrt(delta/(3*np.maximum(n,1)))
        # Favor real image agreement, with a nearby observed-surface depth
        # prior and extra credit for independent original depth agreement.
        near_resid=abs(expected-depth)/np.maximum(expected,1e-8)
        score=rms+52*near_resid+4*(5-n)-4*np.minimum(depth_votes,3)
        score[(n<2)|(adjacent[:,-1]>62)|(near_resid>.15)]=np.inf
    order=np.lexsort((depth,score,flat)); pix,first=np.unique(flat[order],return_index=True)
    sample=photo_pix[order[first]]
    px=pix%w;py=pix//w
    add=missing[py,px]&np.isfinite(score[order[first]])
    correction=np.zeros(len(px))
    if a.anchor_align:
        chair_depth=minimum_filter(render_depth(p3,target,k,(h,w)),3,mode='constant',cval=np.inf)
        old=chair_depth[py,px]
        estimate=depth[order[first]]
        eligible=np.isfinite(old)
        diff=np.zeros_like(old)
        diff[eligible]=(old[eligible]-estimate[eligible])/estimate[eligible]
        eligible &= (abs(diff)<.18)
        if eligible.sum()>=9:
            dist,ids=cKDTree(np.c_[px[eligible],py[eligible]]).query(np.c_[px,py],k=9)
            proposed=np.median(diff[eligible][ids],axis=1)
            correction=np.where(dist[:,-1]<=62,np.clip(proposed,-.1,.1),0)
    px=px[add];py=py[add];pts_world=vol[sample[add]]
    if a.anchor_align:
        dep=depth[order[first]][add]*(1+correction[add])
        pts_world=camera_points(px,py,dep,k)@target[:3,:3].T+target[:3,3]
    cols=np.full((len(px),len(cameras),3),np.nan)
    for j,inst in matches.items():
        keep,ij,d=project(pts_world,cameras[j],k,(h,w));u,v=ij.T
        # Visible in both the photo silhouette and the reconstructed hull.
        hull=minimum_filter(render_depth(vol,cameras[j],k,(h,w)),3,mode='constant',cval=np.inf)
        z=photo_buffers[j][v,u]
        valid_surface=(abs(d-hull[v,u])<=.016*d)
        if a.photo_sweep:
            valid_surface=np.isfinite(z)&(abs(d-z)<=.045*d)
        use=(masks[j][v,u]==inst)&valid_surface&(~np.isfinite(z)|(d<=z*1.03))
        pic=np.array(Image.open(room/'verified'/'input_rgb'/names[j]).convert('RGB'))
        cols[keep[use],j]=pic[v[use],u[use]]
    visible=np.isfinite(cols[:,:,0]).sum(1)>=1
    use=np.flatnonzero(visible)
    texture=np.nanmedian(cols[use],axis=1).round().clip(0,255).astype('u1')
    pts_world=pts_world[use];px=px[use];py=py[use]
    np.savez_compressed(a.out/'chair-hull-appearance.npz',points=pts_world,colors=texture,
                        source_photo_count=np.isfinite(cols[use,:,0]).sum(1))
    visual=known.copy();visual[py,px]=texture
    mask=visual.copy();mask[py,px]=(.43*texture+.57*np.array([90,235,169])).astype('u1')
    yy,xx=np.where(np.isfinite(render_depth(p3,target,k,(h,w))))
    if len(px):
        xx=np.r_[xx,px];yy=np.r_[yy,py]
    x0=max(0,int(xx.min()-18));x1=min(w,int(xx.max()+19));y0=max(0,int(yy.min()-18));y1=min(h,int(yy.max()+19))
    sl=np.s_[y0:y1,x0:x1]
    report={}
    for nm,(c,truth) in read_reference(room/'raw',{'DSCF4668.JPG','DSCF4671.JPG','DSCF4674.JPG'}).items():
        actual=render_depth(truth,c,k,(h,w))
        before=minimum_filter(render_depth(base,c,k,(h,w)),3,mode='constant',cval=np.inf)
        guess=minimum_filter(render_depth(pts_world,c,k,(h,w)),3,mode='constant',cval=np.inf)
        add=~np.isfinite(before)&np.isfinite(guess)
        r,ok=accuracy(guess,actual)
        report[nm]=dict(added=int(add.sum()),checkable=int((add&r).sum()),agreed=int((add&ok).sum()))
    photo=np.array(Image.open(room/'raw'/'DSCF4671.JPG').convert('RGB'))
    image=Image.new('RGB',(2*(x1-x0)+30,2*(y1-y0+25)+12),(19,25,32));pen=ImageDraw.Draw(image)
    for i,(label,im) in enumerate([('Before',known),('Chair outline fill (inferred)',visual),('Green: added chair surface',mask),('Withheld real photo',photo)]):
        x=10+i%2*(x1-x0+10);y=8+i//2*(y1-y0+25)
        pen.text((x,y),label,fill='white');image.paste(Image.fromarray(im[sl]),(x,y+18))
    image.save(a.out/'Living room - chair outline test.png')
    output=dict(appearance_only=True,anchor_aligned=a.anchor_align,photo_sweep=a.photo_sweep,source_cameras=len(matches),minimum_source_silhouettes=a.support,
         added_target_pixels=len(px),two_texture_votes=int((np.isfinite(cols[use,:,0]).sum(1)>=2).sum()),
         imputed_rgb_mae=float(abs(photo[py,px].astype(float)-texture).mean()) if len(px) else None,per_view=report)
    (a.out/'report.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))


if __name__=='__main__':main()
