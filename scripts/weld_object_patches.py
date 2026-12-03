"""Stitch nearby compatible mesh patches from different photos, per object."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.ndimage import minimum_filter

from perception.reconstruction.benchmark import render_depth,fit_similarity
from scripts.learned_depth_gap_loop import room_scene
from scripts.mipnerf_object_mesh import sample_mesh
from scripts.mipnerf_room_bench import camera_pose,accuracy,TEST,name


def normals_for(points,faces,source,centers):
    a,b,c=points[faces].transpose(1,0,2)
    ns=np.cross(b-a,c-a)
    center=(a+b+c)/3
    reverse=(ns*(centers[source]-center)).sum(1)<0
    ns[reverse]*=-1
    normal=np.zeros_like(points)
    views=np.zeros(len(points),int)
    for j in range(3):
        v=faces[:,j]
        np.add.at(normal,v,ns)
        views[v]=source
    mag=np.linalg.norm(normal,axis=1)
    normal/=np.maximum(mag[:,None],1e-12)
    return normal,views


def weld(points,faces,owner,views,normal,radius):
    """No identity crossing, no opposite normals, no unbounded transitive chain."""
    parent=np.arange(len(points))
    # Pick the strongest original vertex, not a new averaged depth.
    support=np.bincount(faces.ravel(),minlength=len(points))
    rank=np.lexsort((np.arange(len(points)),-support))
    anchored=np.full(len(points),-1,int)
    for obj in np.unique(owner):
        indices=np.flatnonzero(owner==obj)
        near=cKDTree(points[indices])
        order=rank[owner[rank]==obj]
        for first in order:
            if anchored[first]>=0:continue
            anchored[first]=first
            for j in near.query_ball_point(points[first],radius):
                second=indices[j]
                if anchored[second]>=0 or views[second]==views[first]:continue
                delta=points[second]-points[first]
                if normal[first]@normal[second]<.86:continue
                if max(abs(normal[first]@delta),abs(normal[second]@delta))>.27*radius:continue
                # Do not fold two vertices of a real triangle onto the same tracked vertex.
                anchored[second]=first
    parent=np.where(anchored<0,parent,anchored)
    f=parent[faces]
    key=np.sort(f,axis=1)
    good=(key[:,0]!=key[:,1])&(key[:,1]!=key[:,2])
    sf=np.flatnonzero(good)
    _,first=np.unique(key[sf],axis=0,return_index=True)
    keep=sf[np.sort(first)]
    v,idx=np.unique(f[keep],return_inverse=True)
    return v,idx.reshape(-1,3),keep


def topology(points,faces,owner):
    if not len(faces):return {}
    a,b,c=points[faces].transpose(1,0,2)
    area=np.linalg.norm(np.cross(b-a,c-a),axis=1)*.5
    valid=area>1e-12
    f=faces[valid];area=area[valid]
    n=len(points)
    uf=f.ravel();vf=np.roll(f,-1,axis=1).ravel()
    graph=coo_matrix((np.ones(len(uf)),(uf,vf)),shape=(n,n))
    _,label=connected_components(graph,directed=False)
    out={}
    for obj in np.unique(owner[f[:,0]]):
        ok=owner[f[:,0]]==obj
        weights=np.bincount(label[f[ok,0]], weights=area[ok])
        pct=float(weights.max()/max(weights.sum(),1e-12))
        out[str(obj)]=dict(components=int((weights>0).sum()),largest_area_fraction=pct,faces=int(ok.sum()))
    return out


def main():
    import pycolmap as colmap
    p=argparse.ArgumentParser(description=__doc__)
    for z in ("room","mesh","learned","out"):p.add_argument(z,type=Path)
    p.add_argument("--room-run",type=Path,help="Use an alternative RGB reconstruction in its own pose frame")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    pts,cols,poses,k,names,photos=room_scene(a.room,a.room_run)
    with np.load(a.learned) as f:q=f["points"]
    with np.load(a.mesh) as f:p,c,owner,faces,src=(f[n] for n in ("points","colors","owner","triangles","source"))
    normal,views=normals_for(p,faces,src,poses[:,:3,3])
    scale=float(np.median((pts-poses[2,:3,3])@poses[2,:3,2]))
    levels=[.0014,.0023,.0033]
    prev=topology(p,faces,owner)
    result={}
    candidates={}
    for ratio in levels:
        idx,new,f=weld(p,faces,owner,views,normal,ratio*scale)
        name0=f"r{int(ratio*100000):03d}"
        candidates[name0]=(p[idx],c[idx],new)
        np.savez_compressed(a.out/(name0+".npz"),points=p[idx],colors=c[idx],owner=owner[idx],
                            triangles=new,source=src[f])
        result[name0]=dict(point_count=len(idx),triangle_count=len(new),radius=ratio*scale,
                           topology=topology(p[idx],new,owner[idx]))
    # Evaluate after all mesh variants are fixed, against unchanged real holdouts.
    ref=colmap.Reconstruction(a.room/"raw")
    centers=np.stack([camera_pose(ref.find_image_with_name(n)) for n in names])[:,:3,3]
    s,r,t,_=fit_similarity(poses[:,:3,3],centers)
    views_ref=[]
    for i in TEST:
        im=ref.find_image_with_name(name(i));cam=camera_pose(im);shape=photos[0].shape[:2]
        truth=render_depth(np.array([ref.points3D[j.point3D_id].xyz for j in im.points2D if j.has_point3D()]),
                         cam,k,shape)
        base=minimum_filter(render_depth(np.concatenate((pts,q))@r.T*s+t,cam,k,shape),
                            size=3,mode="constant",cval=np.inf)
        views_ref.append((cam,truth,base))
    def evaluate(qp,qc,t0):
        dense,_=sample_mesh(qp,qc,t0)
        covered=matched=0
        for cam,truth,base in views_ref:
            prop=minimum_filter(render_depth(dense@r.T*s+t,cam,k,truth.shape),size=3,mode="constant",cval=np.inf)
            fill=np.where(np.isfinite(base),base,prop)
            covered+=np.isfinite(fill).sum()
            matched+=accuracy(fill,truth)[1].sum()
        return dict(covered=int(covered),depth_agreement=int(matched))
    base=evaluate(p,c,faces)
    for name0,g in candidates.items():result[name0]["heldout"]=evaluate(*g)
    report=dict(baseline=dict(points=len(p),triangles=len(faces),topology=prev,heldout=base),variants=result)
    (a.out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":main()
