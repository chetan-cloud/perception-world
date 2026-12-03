"""Reduce interior mesh faceting without rounding object silhouettes or holes."""
import argparse,json
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter

from perception.reconstruction.benchmark import render_depth,fit_similarity
from scripts.learned_depth_gap_loop import room_scene
from scripts.mipnerf_object_mesh import sample_mesh
from scripts.mipnerf_room_bench import TEST,accuracy,camera_pose,name
from scripts.weld_object_patches import normals_for


def edges_and_pairs(faces):
    e0=np.stack((faces,np.roll(faces,-1,axis=1)),axis=-1).reshape(-1,2)
    eid=np.repeat(np.arange(len(faces)),3)
    e0=np.sort(e0,axis=1)
    sort=np.lexsort((e0[:,1],e0[:,0]))
    edge,first,count=np.unique(e0[sort],axis=0,return_index=True,return_counts=True)
    pair=eid[sort][np.c_[first[count==2],first[count==2]+1]]
    return edge,count,pair


def face_normals(p,f,source,centers):
    a,b,c=p[f].transpose(1,0,2)
    n=np.cross(b-a,c-a)
    choose=(n*(centers[source]-(a+b+c)/3)).sum(1)<0
    n[choose]*=-1
    n=n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-10)
    return n


def smooth_interior(p,f,source,centers,scale,passes):
    edge,count,pairs=edges_and_pairs(f)
    normals,_=normals_for(p,f,source,centers)
    n=face_normals(p,f,source,centers)
    cos=(n[pairs[:,0]]*n[pairs[:,1]]).sum(1)
    pin=np.zeros(len(p),bool)
    pin[edge[count!=2].ravel()]=True
    two=edge[count==2]
    pin[two[cos<.65].ravel()]=True
    # Pin open boundaries and true creases, not entire one-ring strips.
    a,b=edge.T
    same=(normals[a]*normals[b]).sum(1)>.88
    a,b=a[same],b[same]
    src=np.r_[a,b];tgt=np.r_[b,a]
    weights=np.bincount(src,minlength=len(p))
    limit=scale*.0016
    q=p.copy()
    for _ in range(passes):
        for gain in (.40,-.24):
            offset=np.zeros_like(p)
            np.add.at(offset,src,q[tgt]-q[src])
            offset/=np.maximum(1,weights[:,None])
            # Only change the local normal direction, retaining the exact
            # boundary projection and original source-pixel colors.
            step=(offset*normals).sum(1)[:,None]*normals
            step[pin]=0
            q+=gain*step
            drift=q-p
            norm=np.linalg.norm(drift,axis=1)
            q=p+drift*np.minimum(1.,limit/np.maximum(norm,1e-12))[:,None]
    q[pin]=p[pin]
    def cross(x):
        u,v,w=x[f].transpose(1,0,2)
        return np.cross(v-u,w-u)
    old_cross=cross(p)
    for _ in range(6):
        bad=(old_cross*cross(q)).sum(1)<=0.
        if not bad.any():break
        q[np.unique(f[bad])]=p[np.unique(f[bad])]
    assert np.array_equal(q[pin],p[pin]) and not ((old_cross*cross(q)).sum(1)<0).any()
    stable=~pin[two].any(1)
    def roughness(pos):
        v=face_normals(pos,f,source,centers)
        angle=np.degrees(np.arccos(np.clip((v[pairs[:,0]]*v[pairs[:,1]]).sum(1),-1,1)))
        a=angle[stable]
        return dict(interior_edges=len(a),median_deg=float(np.median(a)) if len(a) else None,
                    p90_deg=float(np.quantile(a,.9)) if len(a) else None)
    return q,dict(pinned_vertices=int(pin.sum()),moved_vertices=int((np.linalg.norm(q-p,axis=1)>1e-10).sum()),
                  before=roughness(p),after=roughness(q))


def main():
    import pycolmap as c
    cli=argparse.ArgumentParser(description=__doc__)
    for n in ("room","mesh","learned","out"):cli.add_argument(n,type=Path)
    cli.add_argument("--room-run",type=Path)
    a=cli.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    cloud,_,poses,k,names,photos=room_scene(a.room,a.room_run)
    with np.load(a.mesh) as f:p,colors,owners,faces,source=(f[n] for n in ("points","colors","owner","triangles","source"))
    with np.load(a.learned) as f:old=f["points"]
    scale=float(np.median((cloud-poses[2,:3,3])@poses[2,:3,2]))
    variants={}
    for iterations in (2,4,7):
        q,diag=smooth_interior(p,faces,source,poses[:,:3,3],scale,iterations)
        np.savez_compressed(a.out/f"pass-{iterations}.npz",points=q,colors=colors,
                            owner=owners,triangles=faces,source=source)
        variants[iterations]=[q,diag]
    ref=c.Reconstruction(a.room/"raw")
    all_c=np.stack([camera_pose(ref.find_image_with_name(n)) for n in names])
    s,r,t,_=fit_similarity(poses[:,:3,3],all_c[:,:3,3])
    records=[]
    h,w=photos[0].shape[:2]
    old=np.concatenate((cloud,old))@r.T*s+t
    for key in TEST:
        im=ref.find_image_with_name(name(key));cam=camera_pose(im)
        truth=render_depth(np.array([ref.points3D[j.point3D_id].xyz for j in im.points2D if j.has_point3D()]),cam,k,(h,w))
        existing=minimum_filter(render_depth(old,cam,k,(h,w)),size=3,mode="constant",cval=np.inf)
        records.append((cam,truth,existing))
    def grade(points):
        dense,_=sample_mesh(points,colors,faces)
        dense=dense@r.T*s+t
        visible=correct=0
        for cam,truth,base in records:
            z=minimum_filter(render_depth(dense,cam,k,(h,w)),size=3,mode="constant",cval=np.inf)
            final=np.where(np.isfinite(base),base,z)
            visible+=np.isfinite(final).sum();correct+=accuracy(final,truth)[1].sum()
        return dict(covered=int(visible),depth_agreement=int(correct))
    reports=dict(baseline=grade(p),variants={})
    for i,(q,m) in variants.items():reports["variants"][i]={**m,"heldout":grade(q)}
    (a.out/"report.json").write_text(json.dumps(reports,indent=2)+"\n")
    print(json.dumps(reports,indent=2))

if __name__=="__main__":main()
