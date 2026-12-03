"""Compare conservative five-photo background consensus without repainting the original dots."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import minimum_filter,binary_dilation
from perception.reconstruction.benchmark import camera_points,fit_similarity,render_depth
from scripts.fill_curved_object_gaps import read_reference
from scripts.learned_depth_gap_loop import align_depth,adjust_local
from scripts.observed_surface_bench import project
from scripts.mipnerf_room_bench import accuracy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('room',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--sigma',type=int,default=12)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    d=a.room;g=d/'generation'
    with np.load(d/'verified'/'geometry.npz') as f:
        poses,k,names=(f[x] for x in ('poses','intrinsics','image_names'))
        p0=np.r_[f['points'],f['fill']]
    with np.load(g/'target-meta.npz') as f:holes,known=f['mask'],f['known_rgb']
    with np.load(g/'ref-cameras.npz') as f:centers,target=f['centers'],f['cam']
    with np.load(d/'object-mesh-final'/'segmented-inputs.npz') as f:labels=f['labels']
    with np.load(d/'learned-depth-check'/'room-edge-518'/'relative-depth.npz') as f:relative=f['depths']
    s,r,t,_=fit_similarity(poses[:,:3,3],centers)
    cp=poses.copy();cp[:,:3,:3]=r@poses[:,:3,:3];cp[:,:3,3]=poses[:,:3,3]@r.T*s+t
    base=p0@r.T*s+t
    h,w=holes.shape
    layers=np.full((len(cp),h*w),np.inf)
    maps=np.zeros((len(cp),h*w,3),'u1')
    for i,cam in enumerate(cp):
        z=render_depth(base,cam,k,(h,w))
        # Reserve whole object outlines and their fringe; structural fills
        # must not borrow colors across furniture boundaries.
        allowed=~binary_dilation(labels[i]>0,iterations=5)
        anchored=np.where(allowed,z,np.inf)
        inv,sc,ok,_=align_depth(relative[i],anchored)
        inv=adjust_local(inv,sc,ok,anchored,a.sigma,edge_aware=True)
        vy,ux=np.where(allowed&(inv>0))
        z0=sc/inv[vy,ux]
        lo,hi=np.quantile(anchored[ok],[.03,.97])
        keep=(z0>lo*.85)&(z0<hi*1.18)
        vy,ux,z0=vy[keep],ux[keep],z0[keep]
        pts=camera_points(ux,vy,z0,k)@cam[:3,:3].T+cam[:3,3]
        image=np.array(Image.open(d/'verified'/'input_rgb'/names[i]).convert('RGB'))
        colors=image[vy,ux]
        ids,uv,dep=project(pts,target,k,(h,w));x,y=uv.T
        new=holes[y,x]
        colors=colors[ids[new]]; dep=dep[new];ix=x[new]+y[new]*w
        order=np.lexsort((dep,ix));cells,jj=np.unique(ix[order],return_index=True)
        first=order[jj]
        layers[i,cells]=dep[first];maps[i,cells]=colors[first]
    occupied=np.isfinite(layers);val=np.where(occupied,layers,0)
    dx=abs(val[:,None]-val[None,:])
    # An agreeing color also helps avoid merging curtain folds with a wall.
    n0=maps.astype('i2')
    cl=np.abs(n0[:,None]-n0[None,:]).mean(3)
    votes=(dx<=.035*np.maximum(val[:,None],1e-8))&(cl<=37)&occupied[:,None]&occupied[None,:]
    v=votes.sum(1); best=v.argmax(0);ix=np.arange(h*w)
    metrics={};looks=[('Before',known)]
    ref=read_reference(d/'raw',{'DSCF4668.JPG','DSCF4671.JPG','DSCF4674.JPG'})
    for level in (2,3,4):
        sel=v[best,ix]>=level
        x=ix[sel]%w;y=ix[sel]//w
        z=layers[best[sel],ix[sel]]
        world=camera_points(x,y,z,k)@target[:3,:3].T+target[:3,3]
        c=maps[best[sel],ix[sel]]
        np.savez_compressed(a.out/f'background-{level}.npz',points=world,colors=c)
        data={}
        for nm,(cam,tr) in ref.items():
            truth=render_depth(tr,cam,k,(h,w))
            before=minimum_filter(render_depth(base,cam,k,(h,w)),3,mode='constant',cval=np.inf)
            after=minimum_filter(render_depth(world,cam,k,(h,w)),3,mode='constant',cval=np.inf)
            visible=~np.isfinite(before)&np.isfinite(after)
            truthmask,hit=accuracy(after,truth)
            data[nm]={'added':int(visible.sum()),'checkable':int((visible&truthmask).sum()),'agree':int((visible&hit).sum())}
        metrics[level]={'staging':len(world),'views':data}
        img=known.copy();img[y,x]=c;looks.append((f'{level} agreeing photo/depth votes',img))
    panel=Image.new('RGB',(2*500+35,2*365+22),(20,26,34));pen=ImageDraw.Draw(panel)
    for i,(label,img) in enumerate(looks):
        x=12+(i%2)*510;y=8+i//2*365
        pen.text((x,y),label,fill='white')
        im=Image.fromarray(img);im.thumbnail((500,336));panel.paste(im,(x,y+20))
    panel.save(a.out/'Living room - background consensus test.png')
    (a.out/'report.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps(metrics,indent=2),flush=True)


if __name__=='__main__':main()
