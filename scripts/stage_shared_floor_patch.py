"""Stage a separate, assumption-labeled floor/rug appearance patch with silhouettes protected."""
import argparse
import json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from scipy.ndimage import binary_dilation
from perception.reconstruction.benchmark import fit_similarity
from scripts.learned_depth_gap_loop import room_scene
from scripts.observed_surface_bench import project
from scripts.room_background_plane_mesh import fit_supported_plane


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('room',type=Path);cli.add_argument('out',type=Path)
    args=cli.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    p,_,poses,k,names,_=room_scene(args.room)
    gr=args.room/'generation'
    with np.load(gr/'ref-cameras.npz') as f: centers,target=f['centers'],f['cam']
    with np.load(gr/'target-meta.npz') as f: holes,known,z=f['mask'],f['known_rgb'],f['depth']
    with np.load(args.room/'object-mesh-final/segmented-inputs.npz') as f: labels=f['labels']
    scale=float(np.median((p-poses[2,:3,3])@poses[2,:3,2]))
    h,w=holes.shape
    i,uv,_=project(p,poses[2],k,(h,w))
    x,y=uv.T
    seeds=p[i[(y>=.54*h)&(labels[2,y,x]==0)]]
    up=-poses[:,:3,1].mean(0);up/=np.linalg.norm(up)
    pt,basis,n,anchors=fit_supported_plane(seeds,up,scale)
    a,R,t,_=fit_similarity(poses[:,:3,3],centers)
    origin=pt@R.T*a+t; normal=R@n
    anchors_ref=anchors@R.T*a+t
    _,bounds,_=project(anchors_ref,target,k,(h,w))
    mask=np.zeros((h,w),dtype='u1')
    cv2.fillConvexPoly(mask,cv2.convexHull(bounds.astype('i4')),1)
    mask=cv2.erode(mask,np.ones((13,13),'u1')).astype(bool)
    ys,xs=np.indices((h,w))
    rays=np.stack((xs,ys,np.ones_like(xs)),axis=-1)@np.linalg.inv(k).T@target[:3,:3].T
    norms=rays@normal
    proposal_z=np.divide((origin-target[:3,3])@normal,norms,out=np.full((h,w),np.inf),where=abs(norms)>1.e-8)
    valid=np.isfinite(proposal_z)&np.isfinite(z)&(proposal_z>0)
    # Protect boundaries close to nearer observed objects; never fill over a photo.
    foreground=np.zeros_like(mask)
    foreground[valid]=(z[valid]<.975*proposal_z[valid])
    safe=holes & mask & ~binary_dilation(foreground,iterations=6) & (proposal_z>0) & np.isfinite(proposal_z)
    y,x=np.where(safe)
    p3=target[:3,3]+rays[safe]*proposal_z[safe,None]
    test=known.copy();test[holes&~safe]=[27,32,37];test[safe]=(255,0,221)
    Image.fromarray(test).save(args.out/'candidate-floor-mask.png')
    np.savez_compressed(args.out/'floor-candidate.npz',points=p3,pixels=np.c_[x,y],mask=safe,
                        plane_origin=origin,plane_normal=normal,intrinsics=k,pose=target)
    (args.out/'stage.json').write_text(json.dumps(dict(real_floor_anchors=len(anchors),candidate_pixels=len(p3),
        appearance_only=True,geometry_promoted=0),indent=2)+'\n')
    print((args.out/'stage.json').read_text())


if __name__=='__main__':main()
