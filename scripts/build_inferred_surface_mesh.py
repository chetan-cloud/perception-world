"""Connect optional fill samples into surface sheets, never across object boundaries."""
import argparse
import json
from pathlib import Path

import numpy as np
from perception.reconstruction.benchmark import camera_points,fit_similarity
from scripts.observed_surface_bench import project


def gridded(points,colors,cam,k,shape,smooth=False):
    h,w=shape
    ids,uv,z=project(points,cam,k,shape)
    key=uv[:,0]+w*uv[:,1]
    order=np.lexsort((z,key));cells,first=np.unique(key[order],return_index=True)
    first=order[first]; sel=ids[first]
    uy,ux=cells//w,cells%w
    x=points[sel].copy();c=colors[sel]
    zbuf=np.full(shape,np.nan);zbuf[uy,ux]=z[first]
    if smooth:
        base=zbuf.copy()
        for _ in range(3):
            here=zbuf[1:-1,1:-1]
            neighbors=np.stack([zbuf[2:,1:-1],zbuf[:-2,1:-1],zbuf[1:-1,2:],zbuf[1:-1,:-2]])
            valid=np.isfinite(neighbors).all(0)&np.isfinite(here)
            delta=np.zeros_like(here)
            delta[valid]=abs(neighbors[:,valid]-here[valid]).max(0)
            valid &= delta<.022*here
            new=here.copy()
            new[valid]=np.clip(.70*here[valid]+.30*neighbors[:,valid].mean(0),
                               .9965*base[1:-1,1:-1][valid],1.0035*base[1:-1,1:-1][valid])
            zbuf[1:-1,1:-1]=new
        moved=zbuf[uy,ux]!=base[uy,ux]
        q=camera_points(ux[moved],uy[moved],zbuf[uy[moved],ux[moved]],k)
        x[moved]=q@cam[:3,:3].T+cam[:3,3]
    else:moved=np.zeros(len(x),bool)
    grid=np.full(shape,-1,'i4');grid[uy,ux]=np.arange(len(x))
    a,b,d,e=grid[:-1,:-1],grid[:-1,1:],grid[1:,:-1],grid[1:,1:]
    faces=[]
    all4=(a>=0)&(b>=0)&(d>=0)&(e>=0)
    for tri,exclude in ((np.stack((a,b,d),-1),np.zeros_like(all4)),(np.stack((b,e,d),-1),np.zeros_like(all4)),
                        (np.stack((a,b,e),-1),d>=0),(np.stack((a,e,d),-1),b>=0)):
        yes=(tri>=0).all(-1)&~exclude
        got=tri[yes]
        ## Omit steep depth breaks rather than joining the two sides of an edge.
        zz=zbuf[uy[got],ux[got]]
        sane=np.isfinite(zz).all(1)&(np.ptp(zz,axis=1)<=.027*np.min(zz,axis=1))
        faces.append(got[sane])
    q=np.concatenate(faces)
    return x,c,q,dict(vertices=len(x),triangles=len(q),interior_vertex_moves=int(moved.sum()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('room',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True);d=a.room;g=d/'generation';l=d/'learned-depth-check'
    with np.load(d/'verified/geometry.npz') as f:orig,names,k=f['poses'],list(f['image_names']),f['intrinsics']
    with np.load(l/'sweep-fifth-4675-rgb/geometry.npz') as f:alt,other=f['poses'],list(f['image_names'])
    with np.load(g/'ref-cameras.npz') as f:target,known=f['cam'],f['centers']
    with np.load(g/'target-meta.npz') as f:shape=f['mask'].shape
    s,R,t,_=fit_similarity(orig[:,:3,3],known)
    common=sorted(set(names)&set(other))
    s2,R2,t2,_=fit_similarity(orig[[names.index(n) for n in common],:3,3],alt[[other.index(n) for n in common],:3,3])
    files={'tabletop':'wider-tabletop/inferred-appearance-only.npz',
           'floor':'shared-floor-rug/inferred-floor-texture-transfer.npz',
           'chair':'chair-source-depth/chair-source-3.npz'}
    pos=[];rgb=[];tri=[];stats={}
    for label,file in files.items():
        with np.load(g/file) as f:p0,c=f['points'],f['colors']
        q,c,faces,report=gridded(p0,c,target,k,shape,smooth=label=='chair')
        q=((q-t)@R/s)@R2.T*s2+t2
        inds=faces+sum(len(a) for a in pos)
        pos.append(q);rgb.append(c);tri.append(inds);stats[label]=report
    np.savez_compressed(a.out/'surface-sheet.npz',points=np.concatenate(pos),colors=np.concatenate(rgb),triangles=np.concatenate(tri))
    (a.out/'report.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats,indent=2))


if __name__=='__main__':main()
