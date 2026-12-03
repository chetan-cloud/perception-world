"""Try independently photo-posed depth proposals on the chair, with unchanged measurements."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import minimum_filter
from perception.reconstruction.benchmark import camera_points,fit_similarity,render_depth
from scripts.fill_curved_object_gaps import read_reference
from scripts.learned_depth_gap_loop import align_depth,adjust_local
from scripts.observed_surface_bench import project
from scripts.mipnerf_room_bench import accuracy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('room',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    d=a.room;mesh=d/'object-mesh-final';g=d/'generation'
    info=json.loads((mesh/'report.json').read_text())
    idx=max((m for m in info['mesh_instances'] if m['label']=='chair'),key=lambda m:m['triangles'])['id']
    links={2:idx}
    links.update({r['input_view']:r['matched_instance'] for r in info['links'] if r['anchor_id']==idx})
    with np.load(d/'verified'/'geometry.npz') as f:
        poses,k,names=(f[x] for x in ('poses','intrinsics','image_names'))
        p0=np.r_[f['points'],f['fill']]
    with np.load(g/'target-meta.npz') as f:holes,known=f['mask'],f['known_rgb']
    with np.load(g/'ref-cameras.npz') as f: centers,target=f['centers'],f['cam']
    with np.load(mesh/'segmented-inputs.npz') as f:m=f['labels']
    with np.load(d/'learned-depth-check'/'room-edge-518'/'relative-depth.npz') as f:relative=f['depths']
    s,r,t,_=fit_similarity(poses[:,:3,3],centers)
    cp=poses.copy();cp[:,:3,:3]=r@poses[:,:3,:3];cp[:,:3,3]=poses[:,:3,3]@r.T*s+t
    base=p0@r.T*s+t
    h,w=holes.shape; prepared=[]
    for i,ins in links.items():
        z=render_depth(base,cp[i],k,(h,w))
        # Learn a separate affine scale for this photographed object using only its own anchor depths.
        masked=np.where(m[i]==ins,z,np.inf)
        try: inv,scale,valid,_=align_depth(relative[i],masked)
        except ValueError: continue
        inv=adjust_local(inv,scale,valid,masked,10,edge_aware=True)
        low,high=np.quantile(masked[valid],[.01,.99])
        v,u=np.where((m[i]==ins)&(inv>0))
        fitted=scale/inv[v,u]
        ok=(fitted>=low*.93)&(fitted<=high*1.08)
        v,u,fitted=v[ok],u[ok],fitted[ok]
        q=camera_points(u,v,fitted,k)@cp[i,:3,:3].T+cp[i,:3,3]
        rgb=np.array(Image.open(d/'verified'/'input_rgb'/names[i]).convert('RGB'))[v,u]
        keep,uv,dep=project(q,target,k,(h,w));x,y=uv.T
        q,rgb=q[keep],rgb[keep]
        good=holes[y,x]
        prepared.append((q[good],rgb[good],uv[good],dep[good]))
    n=len(prepared)
    if n==0:raise ValueError('No reliably scaled chair depth')
    layers=np.full((n,h*w),np.inf); maps=np.zeros((n,h*w,3),'u1')
    for j,(_,c,uv,z) in enumerate(prepared):
        u,v=uv.T;ix=u+w*v
        order=np.lexsort((z,ix));cells,ii=np.unique(ix[order],return_index=True)
        hit=order[ii]
        layers[j,cells]=z[hit];maps[j,cells]=c[hit]
    finite=np.isfinite(layers)
    # Cluster source proposals in the target camera without using its withheld image.
    other=np.where(finite,layers,0)
    agree=(abs(other[:,None]-other[None,:]) <= .03*np.maximum(other[:,None],1e-7))&finite[:,None]&finite[None,:]
    vote=agree.sum(1)
    best=vote.argmax(0);xx=np.arange(h*w)
    out={}
    for threshold in (1,2,3):
        selected=vote[best,xx]>=threshold
        x=xx[selected]%w;y=xx[selected]//w
        d0=layers[best[selected],xx[selected]]
        world=camera_points(x,y,d0,k)@target[:3,:3].T+target[:3,3]
        colors=maps[best[selected],xx[selected]]
        np.savez_compressed(a.out/f'chair-source-{threshold}.npz',points=world,colors=colors)
        out[threshold]=(world,colors,y,x)
    ref=read_reference(d/'raw',{'DSCF4668.JPG','DSCF4671.JPG','DSCF4674.JPG'})
    results={}
    for q,(world,rgb,y,x) in out.items():
        views={}
        for nm,(cam,t0) in ref.items():
            truth=render_depth(t0,cam,k,(h,w))
            old=minimum_filter(render_depth(base,cam,k,(h,w)),3,mode='constant',cval=np.inf)
            new=minimum_filter(render_depth(world,cam,k,(h,w)),3,mode='constant',cval=np.inf)
            r,ok=accuracy(new,truth)
            a0=~np.isfinite(old)&np.isfinite(new)
            views[nm]=dict(added=int(a0.sum()),checkable=int((a0&r).sum()),agree=int((a0&ok).sum()))
        results[q]=dict(target_added=len(world),per_view=views)
    (a.out/'report.json').write_text(json.dumps(results,indent=2)+'\n')
    with np.load(g/'curved-chair'/'chair-inferred-candidates.npz') as f: x0,y0,x1,y1=map(int,f['crop'])
    sl=np.s_[y0:y1,x0:x1];cw=x1-x0;ch=y1-y0
    panel=[('Before',known)]
    for n,(_,c,y,x) in out.items():
        d0=known.copy();d0[y,x]=c
        panel.append((f'At least {n} input depth vote(s)',d0))
    im=Image.new('RGB',(2*cw+30,2*(ch+25)+10),(19,24,30));dr=ImageDraw.Draw(im)
    for i,(cap,x) in enumerate(panel):
        u=10+i%2*(cw+10);v=8+i//2*(ch+25)
        dr.text((u,v),cap,fill='white');im.paste(Image.fromarray(x[sl]),(u,v+19))
    im.save(a.out/'Living room - chair depth support.png')
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
