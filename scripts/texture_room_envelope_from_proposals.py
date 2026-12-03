"""Compare localized generated color as an optional texture on the room closure."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion,map_coordinates
from scipy.optimize import least_squares
from perception.reconstruction.benchmark import fit_similarity
from scripts.observed_surface_bench import project


def register(gen,origin,known):
    h,w=known.shape; mid=np.array([w/2,h/2])
    gray=origin@np.array([.299,.587,.114]);candidate=gen@np.array([.299,.587,.114])
    g=np.hypot(*np.gradient(gray))
    y,x=np.where(known&(g>12))
    rng=np.random.default_rng(34)
    sub=rng.choice(len(x),min(3800,len(x)),replace=False);x,y=x[sub],y[sub]
    def coords(xx,yy,par):
        X=xx-mid[0];Y=yy-mid[1]
        return (yy+par[1]+par[4]*X+par[5]*Y,xx+par[0]+par[2]*X+par[3]*Y)
    def residual(par):
        return map_coordinates(candidate,coords(x,y,par),order=1,mode='nearest')-gray[y,x]
    best=None
    for hx,hy in [(0,0),(-8,0),(8,0),(0,-8),(0,8)]:
        result=least_squares(residual,[hx,hy,0,0,0,0],bounds=([-18,-18,-.07,-.05,-.05,-.07],[18,18,.07,.05,.05,.07]),
                             loss='soft_l1',f_scale=12,max_nfev=45)
        if best is None or result.cost<best.cost:best=result
    error=float(np.median(abs(best.fun)))
    return lambda x,y:coords(x,y,best.x),error,int(len(x))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('room',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    d=a.room; g=d/'generation';l=d/'learned-depth-check'
    with np.load(d/'verified/geometry.npz') as f:first,names=f['poses'],list(f['image_names'])
    with np.load(l/'sweep-fifth-4675-rgb/geometry.npz') as f:alt,other=f['poses'],list(f['image_names'])
    same=sorted(set(names)&set(other))
    s,R,t,_=fit_similarity(first[[names.index(n) for n in same],:3,3],alt[[other.index(n) for n in same],:3,3])
    with np.load(g/'room-envelope-contained/inferred-room-envelope.npz') as z:
        coords,original,faces=(z[q] for q in ('points','colors','triangles'))
        geometry={key:z[key] for key in z.files if key.startswith('bounds_')}
    original_coords=(coords-t)@R/s
    c=np.zeros_like(original,dtype=float);n=np.zeros(len(original));stats={}
    for seed in (101,378):
        src=g/f'random-{seed}'
        with np.load(src/'target-meta.npz') as f:camera,K,holes,known=(f[k] for k in ('target_pose','intrinsics','mask','known_rgb'))
        h,w=holes.shape
        generated=np.asarray(Image.open(src/'proposal.png').convert('RGB').resize((w,h),Image.Resampling.LANCZOS))
        warp,error,na=register(generated,known,binary_erosion(~holes,iterations=1))
        ids,uv,z=project(original_coords,camera,K,(h,w));u,v=uv.T
        # Paint in stable unseen open areas only, with no real source geometry in front of a given proposal pixel.
        allowed=binary_erosion(holes,iterations=4)[v,u]
        use=allowed&(error<28)
        if np.any(use):
            rgb=np.stack([map_coordinates(generated[:,:,k],warp(u[use],v[use]),order=1,mode='nearest') for k in range(3)],axis=1)
            c[ids[use]]+=rgb;n[ids[use]]+=1
        stats[seed]=dict(registration_luma_median=error,anchor_points=na,eligible_envelope_vertices=int(use.sum()))
    color=original.astype(float)
    use=n>0
    color[use]=.58*color[use]+.42*c[use]/n[use,None]
    np.savez_compressed(a.out/'textured-envelope.npz',points=coords,colors=color.round().clip(0,255).astype('u1'),triangles=faces,**geometry)
    rep=dict(appearance_only=True,original_colors_preserved=True,generated_vertices=int(use.sum()),sources=stats)
    (a.out/'report.json').write_text(json.dumps(rep,indent=2)+'\n')
    print(json.dumps(rep,indent=2))


if __name__=='__main__':main()
