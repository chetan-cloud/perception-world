"""Build a closed, explicitly inferred room envelope behind the untouched 3D capture."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter,binary_dilation

from perception.reconstruction.benchmark import fit_similarity,render_depth
from scripts.observed_surface_bench import project


def unit(p):
    return p/np.linalg.norm(p)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('room',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--variant',choices=('padded','tight','photo-fitted'),default='padded')
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    root=a.room;g=root/'generation';l=root/'learned-depth-check'
    with np.load(root/'verified/geometry.npz') as f:
        first,names,K=f['poses'],list(f['image_names']),f['intrinsics']
        xyz=np.r_[f['points'],f['fill']]
    with np.load(l/'sweep-fifth-4675-rgb/geometry.npz') as f:
        target,alt=f['poses'],list(f['image_names'])
    with np.load(g/'ref-cameras.npz') as f:ref=f['centers']
    with np.load(g/'shared-floor-rug/floor-candidate.npz') as f:
        plane_r,n_r=f['plane_origin'],f['plane_normal']
    with np.load(root/'object-mesh-final/segmented-inputs.npz') as f:
        masks=f['labels']
    s,R,t,_=fit_similarity(first[:,:3,3],ref)
    common=sorted(set(names)&set(alt))
    ss,rr,tt,_=fit_similarity(first[[names.index(n) for n in common],:3,3],
                               target[[alt.index(n) for n in common],:3,3])
    to_alt=lambda p:p@rr.T*ss+tt
    floor=to_alt((plane_r-t)@R/s)
    up=unit(rr@R.T@n_r)
    if up@(-target[2,:3,1])<0:up=-up
    fi=target[2,:3,2].copy();forward=unit(fi-(fi@up)*up)
    right=unit(np.cross(forward,up))
    if right@target[2,:3,0]<0:right=-right
    axes=np.stack((right,up,forward),axis=1)
    observed=to_alt(xyz)
    camera=first.copy();camera[:,:3,:3]=rr@first[:,:3,:3];camera[:,:3,3]=to_alt(first[:,:3,3])
    bounds=(observed-floor)@axes
    cameras=(camera[:,:3,3]-floor)@axes
    zscale=float(np.median(np.linalg.norm(observed-target[2,:3,3],axis=1)))
    lo,hi=np.quantile(bounds,[.003,.997],axis=0)
    # The closure geometry is a padded visualization envelope, not an
    # exact claimed room dimension. Cameras are kept strictly inside it.
    margin=.14 if a.variant=="padded" else .05
    lo=np.minimum(lo,cameras.min(0))-margin*zscale
    hi=np.maximum(hi,cameras.max(0))+margin*zscale
    lo[1]=min(0.,np.quantile(bounds[:,1],.01)-.018*zscale)
    hi[1]=max(hi[1],cameras[:,1].max()+.43*zscale)
    if not np.all((cameras>lo)&(cameras<hi)):
        raise ValueError('The calibrated cameras must be within the envelope.')
    photos=[np.array(Image.open(root/'verified'/'input_rgb'/n).convert('RGB')) for n in names]
    h,w=photos[0].shape[:2]
    measured=[minimum_filter(render_depth(observed,c,K,(h,w)),3,mode='constant',cval=np.inf) for c in camera]
    fitted=[]
    if a.variant=='photo-fitted':
        # Let source photographs vote for candidate structural walls, not
        # for the foreground of furniture. Fall back to the conservative box
        # if a candidate lacks actual vertical and lateral span.
        background=np.zeros(len(observed),np.uint8)
        for j,c0 in enumerate(camera):
            ids,uv,z=project(observed,c0,K,(h,w));u,v=uv.T
            oc=measured[j][v,u]
            background[ids]+=(masks[j][v,u]==0)&np.isfinite(oc)&(abs(z-oc)<.05*z)
        coords=bounds[(background>=2)&(bounds[:,1]>.10*zscale)]
        if len(coords)>2500:
            for dim in (0,2):
                orth=2 if dim==0 else 0
                for side in (0,1):
                    quant=np.quantile(coords[:,dim],.38 if side==0 else .62)
                    rr0=coords[coords[:,dim]<=quant] if side==0 else coords[coords[:,dim]>=quant]
                    if len(rr0)<100:continue
                    limits=(lo[dim],cameras[:,dim].min()-.14*zscale) if side==0 else (cameras[:,dim].max()+.14*zscale,hi[dim])
                    if limits[0]>=limits[1]:continue
                    good=[]
                    for edge in np.linspace(*limits,32):
                        keep=rr0[abs(rr0[:,dim]-edge)<.027*zscale]
                        if len(keep)<125:continue
                        width,height=np.ptp(np.quantile(keep[:,[orth,1]],[.05,.95],axis=0),axis=0)
                        if width<.31*zscale or height<.22*zscale:continue
                        good.append((len(keep)*min(width,height),edge,len(keep)))
                    if good:
                        _,edge,n=max(good)
                        if side:hi[dim]=edge
                        else:lo[dim]=edge
                        fitted.append(dict(axis=dim,side=side,point_support=n,bound=float(edge)))
    blank=np.array([[113,105,94],[151,142,128],[109,96,80],[151,142,128],[116,105,91],[125,117,101]],float)
    out_pos=[];out_col=[];out_f=[];stats=[]
    for face in range(6):
        dim=face//2; side=face%2; other=[i for i in range(3) if i!=dim]
        a0,a1=np.meshgrid(np.linspace(lo[other[0]],hi[other[0]],65),np.linspace(lo[other[1]],hi[other[1]],57),indexing='ij')
        q=np.zeros((a0.size,3));q[:,dim]=(hi if side else lo)[dim];q[:,other[0]]=a0.ravel();q[:,other[1]]=a1.ravel()
        world=q@axes.T+floor
        c=np.empty((len(q),5,3));c[:]=np.nan
        for j,cam in enumerate(camera):
            ids,uv,z=project(world,cam,K,(h,w));u,v=uv.T
            refz=measured[j][v,u]
            clear=(masks[j][v,u]==0)&np.isfinite(refz)&(abs(z-refz)<=.07*z)
            c[ids[clear],j]=photos[j][v[clear],u[clear]]
        support=np.isfinite(c[:,:,0]).sum(1)
        known=support>=2
        cols=np.repeat(blank[face][None],len(q),axis=0)
        if known.any():
            col=np.nanmedian(c[known],axis=1)
            fallback=np.median(col,axis=0)
            cols[:]=.55*blank[face]+.45*fallback
            cols[known]=.35*cols[known]+.65*col
        # Slight orientation-dependent shading makes the inferred volume readable
        # without pretending any unseen texture comes from a photo.
        cols *= np.clip(.965+.054*np.cos((q[:,2]-lo[2])/(hi[2]-lo[2])*2.4),.92,1.02)[:,None]
        grid=np.arange(len(q)).reshape(a0.shape);f0=grid[:-1,:-1].ravel()
        f1=grid[1:,:-1].ravel();f2=grid[:-1,1:].ravel();f3=grid[1:,1:].ravel()
        tris=np.r_[np.c_[f0,f1,f2],np.c_[f1,f3,f2]]
        out_f.append(tris+sum(map(len,out_pos)))
        out_pos.append(world);out_col.append(cols.round().clip(0,255).astype('u1'))
        stats.append(dict(face=face,vertices=len(q),real_color_votes=int(known.sum())))
    np.savez_compressed(a.out/'inferred-room-envelope.npz',points=np.concatenate(out_pos),
                        colors=np.concatenate(out_col),triangles=np.concatenate(out_f), bounds_origin=floor, bounds_axes=axes, bounds_lo=lo, bounds_hi=hi)
    (a.out/'report.json').write_text(json.dumps(dict(appearance_only=True,variant=a.variant,fitted_walls=fitted,
        estimated_render_frame_bounds=dict(lower=lo.tolist(),upper=hi.tolist()),
        camera_locations_inside=int(len(cameras)),faces=stats),indent=2)+'\n')
    print((a.out/'report.json').read_text())


if __name__=='__main__':main()
