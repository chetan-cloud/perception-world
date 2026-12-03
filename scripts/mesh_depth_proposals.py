"""Build separately inspectable meshes from learned-depth additions and frozen object IDs."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter

from perception.reconstruction.benchmark import fit_similarity,render_depth
from scripts.learned_depth_gap_loop import room_scene
from scripts.mipnerf_object_mesh import build_mesh,sample_mesh
from scripts.mipnerf_room_bench import accuracy,camera_pose
from scripts.observed_surface_bench import paint


def main():
    import pycolmap as c
    p=argparse.ArgumentParser(description=__doc__)
    for z in ("room","suggested_depth","out"):p.add_argument(z,type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    points,colors,poses,k,names,photos=room_scene(a.room)
    with np.load(a.suggested_depth,allow_pickle=False) as f:q,qc=f["points"],f["colors"]
    with np.load(a.room/"object-mesh-final/segmented-inputs.npz") as f:labels=f["labels"]
    with np.load(a.room/"object-mesh-final/objects.npz") as f:oldverts,oldcols,oldtri=(f[z] for z in ("points","colors","triangles"))
    original=json.loads((a.room/"object-mesh-final/report.json").read_text())
    anchor=int(np.flatnonzero(names==original["anchor"])[0])
    categories={t["id"]:t["category"] for t in original["input_instances"][anchor]}
    mapped=[np.zeros_like(x) for x in labels]
    mapped[anchor]=labels[anchor]
    for link in original["links"]:
        i=link["input_view"];mapped[i][labels[i]==link["matched_instance"]]=link["anchor_id"]
    seen=[set(x.ravel())-{0} for x in mapped]
    d=[]
    for im,cam in zip(photos,poses):
        before=render_depth(points,cam,k,im.shape[:2])
        proposal=render_depth(q,cam,k,im.shape[:2])
        d.append(np.where(np.isfinite(before),before,proposal))
    blocks=[];offset=0
    for i in range(len(poses)):
        peer={(o,j):o for j,objs in enumerate(seen) if i!=j for o in objs}
        try:v,col,owner,tri=build_mesh(photos,d,mapped,poses,k,i,peer,categories)
        except RuntimeError:continue
        blocks.append((v,col,owner,tri+offset,np.full(len(tri),i,np.uint8)));offset+=len(v)
    if not blocks:raise RuntimeError("No supported learned-depth mesh")
    v,col,oid,tris,src=map(np.concatenate,zip(*blocks))
    np.savez_compressed(a.out/"inferred-object-mesh.npz",points=v,colors=col,owner=oid,triangles=tris,source=src)
    data=c.Reconstruction(a.room/"raw")
    centers=np.stack([camera_pose(data.find_image_with_name(n)) for n in names])
    s,r,t,_=fit_similarity(poses[:,:3,3],centers[:,:3,3])
    def model(pts):return pts@r.T*s+t
    # Sample only for CPU benchmark. The exported arrays are true indexed triangles.
    pold,_=sample_mesh(oldverts,oldcols,oldtri)
    pnew,_=sample_mesh(v,col,tris)
    report={}
    for imname in ("DSCF4668.JPG","DSCF4671.JPG","DSCF4674.JPG"):
        im=data.find_image_with_name(imname)
        cam=camera_pose(im);shape=photos[0].shape[:2]
        frames=[minimum_filter(render_depth(model(p),cam,k,shape),size=3,mode="constant",cval=np.inf)
                for p in (points,pold,q,pnew)]
        old=np.where(np.isfinite(frames[0]),frames[0],frames[1])
        point=np.where(np.isfinite(old),old,frames[2])
        done=np.where(np.isfinite(point),point,frames[3])
        samples=np.array([data.points3D[o.point3D_id].xyz for o in im.points2D if o.has_point3D()])
        truth=render_depth(samples,cam,k,shape)
        report[imname]={"reference_pixels":int(np.isfinite(truth).sum()),
             "original_covered":int(np.isfinite(old).sum()),"point_covered":int(np.isfinite(point).sum()),
             "point_and_mesh_covered":int(np.isfinite(done).sum()),
             "original_correct":int(accuracy(old,truth)[1].sum()),
             "point_correct":int(accuracy(point,truth)[1].sum()),
             "point_and_mesh_correct":int(accuracy(done,truth)[1].sum())}
    total=dict(triangles=len(tris),original_triangles=len(oldtri),
               per_object={str(o):int((oid[tris[:,0]]==o).sum()) for o in np.unique(oid)},
               observed=[int(i) for i in np.unique(oid)],withheld=report)
    (a.out/"report.json").write_text(json.dumps(total,indent=2)+"\n")
    print(json.dumps(total,indent=2))

if __name__=="__main__":main()
