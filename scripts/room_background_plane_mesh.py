"""Recover a large observed background plane without linking foreground objects."""
import argparse,json
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter,binary_erosion
from scipy.spatial import Delaunay

from perception.reconstruction.benchmark import fit_similarity,render_depth
from scripts.learned_depth_gap_loop import room_scene
from scripts.mipnerf_room_bench import TEST,accuracy,camera_pose,name
from scripts.mipnerf_tv_texture import grid_triangles
from scripts.observed_surface_bench import project


def fit_supported_plane(points,up,scale):
    """Estimate the strongest horizontal patch; no plane is inserted without anchors."""
    rng=np.random.default_rng(541)
    sample=points[rng.choice(len(points),size=min(len(points),7000),replace=False)]
    ix=rng.integers(len(sample),size=(720,3))
    a,b,c=sample[ix].transpose(1,0,2)
    normal=np.cross(b-a,c-a)
    lengths=np.linalg.norm(normal,axis=1)
    valid=lengths>1e-6
    normal=normal[valid]/lengths[valid,None];a=a[valid]
    ok=abs(normal@up)>.82
    normal=normal[ok];a=a[ok]
    if not len(a):raise ValueError("No supported broad horizontal plane")
    eps=.0035*scale
    delta=np.abs(sample@normal.T-(normal*a).sum(1))
    count=(delta<eps).sum(0)
    pick=int(np.argmax(count))
    n=normal[pick];pt=a[pick]
    inlier=np.abs((points-pt)@n)<eps
    x=points[inlier]
    if len(x)<1000 or count[pick]<.12*len(sample):
        raise ValueError("The inferred plane has too little support")
    origin=x.mean(0)
    _,_,axes=np.linalg.svd((x-origin),full_matrices=False)
    basis=axes[:2].T
    normal=axes[2]
    if normal@up<0:normal=-normal
    return origin,basis,normal,x


def main():
    import pycolmap as c
    p=argparse.ArgumentParser(description=__doc__)
    for q in ("room","learned","out"):p.add_argument(q,type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    cloud,colors,poses,k,names,photos=room_scene(a.room)
    with np.load(a.learned) as f:other=f["points"]
    with np.load(a.room/"object-mesh-final/segmented-inputs.npz") as f:owners=f["labels"]
    h,w=photos[0].shape[:2]
    anchor=len(poses)//2
    # Prefer the lower camera field and avoid pixels on detected objects.
    j,uv,z=project(cloud,poses[anchor],k,(h,w))
    u,v=uv.T
    supported=cloud[j[(v>.50*h)&(owners[anchor][v,u]==0)]]
    scale=float(np.median((cloud-poses[anchor,:3,3])@poses[anchor,:3,2]))
    up=-poses[:,:3,1].mean(0);up/=np.linalg.norm(up)
    origin,basis,normal,support=fit_supported_plane(supported,up,scale)
    q=(support-origin)@basis
    # Bound synthesis by anchored floor observations. Thin nearly-collinear
    # support is insufficient and a large unsupported triangle is not extrapolated.
    quant=np.floor(q/(.0028*scale)).astype(int)
    _,unique=np.unique(quant,axis=0,return_index=True)
    q=q[unique]
    tri=Delaunay(q)
    maxedge=np.linalg.norm(q[tri.simplices]-q[tri.simplices[:,[1,2,0]]],axis=2).max(1)
    reg=maxedge<.082*scale
    zbuf=[minimum_filter(render_depth(cloud,c,k,(h,w)),size=3,mode="constant",cval=np.inf) for c in poses]
    yy,xx=np.indices((h,w));pixels=np.c_[xx.ravel(),yy.ravel()]
    ray=np.c_[pixels,np.ones(len(pixels))]@np.linalg.inv(k).T
    cam=poses[anchor]; ray=ray@cam[:3,:3].T
    denominator=ray@normal
    depth=np.divide((origin-cam[:3,3])@normal,denominator,
                    out=np.zeros(len(ray)),where=abs(denominator)>1e-8)
    p3=cam[:3,3]+ray*depth[:,None]
    face=tri.find_simplex((p3-origin)@basis)
    area=(depth>0)&(face>=0)&reg[face]
    xx,yy=pixels.T
    # Only photographed background. Known silhouettes and real near occluders stay separate.
    safe=area&(owners[anchor][yy,xx]==0)
    good=np.isfinite(zbuf[anchor][yy,xx])
    safe &= ~good|(abs(zbuf[anchor][yy,xx]-depth)<.018*depth)
    pts=p3[safe];u=xx[safe];v=yy[safe];colors=photos[anchor][v,u]
    agreement=np.zeros(len(pts),int);conflict=np.zeros(len(pts),bool)
    for i,cam in enumerate(poses):
        if i==anchor:continue
        ids,uv,z=project(pts,cam,k,(h,w));ui,vi=uv.T
        b=zbuf[i][vi,ui]
        known=np.isfinite(b)
        visibility=~known|(abs(b-z)<.025*z)
        photometric=abs(photos[i][vi,ui].astype(float)-colors[ids]).mean(1)<26
        agreement[ids]+=visibility&photometric&(owners[i][vi,ui]==0)
        conflict[ids]|=known&(z<.96*b)&(owners[i][vi,ui]==0)
    keep=(agreement>=2)&~conflict
    pts=pts[keep];colors=colors[keep];u=u[keep];v=v[keep]
    grid=np.full((h,w),-1,dtype=int);grid[v,u]=np.arange(len(u))
    faces=grid_triangles(grid)
    np.savez_compressed(a.out/"background-plane.npz",points=pts,colors=colors,triangles=faces)
    ref=c.Reconstruction(a.room/"raw")
    centers=np.stack([camera_pose(ref.find_image_with_name(n)) for n in names])[:,:3,3]
    s,r,t,_=fit_similarity(poses[:,:3,3],centers)
    old=np.concatenate((cloud,other))@r.T*s+t
    new=pts@r.T*s+t
    views={}
    for key in TEST:
        im=ref.find_image_with_name(name(key));cam=camera_pose(im)
        z0,z1=(minimum_filter(render_depth(p,cam,k,(h,w)),size=3,mode="constant",cval=np.inf) for p in (old,new))
        d=render_depth(np.array([ref.points3D[m.point3D_id].xyz for m in im.points2D if m.has_point3D()]),cam,k,(h,w))
        new_pixels=~np.isfinite(z0)&np.isfinite(z1)
        src=new_pixels&np.isfinite(d)
        views[name(key)]=dict(added=int(new_pixels.sum()),reference_count=int(src.sum()),
                              new_correct=int((src&accuracy(z1,d)[1]).sum()))
    report=dict(plane_anchors=len(support),texture_samples=len(pts),triangles=len(faces),withheld=views)
    (a.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":main()
