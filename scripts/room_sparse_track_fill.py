"""Recover small RGB-backed gaps using tracks derived from only the model inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap
from scipy.ndimage import minimum_filter
from perception.reconstruction.benchmark import camera_points, render_depth
from scripts.learned_depth_gap_loop import room_scene
from scripts.mipnerf_dense_loop import arrays
from scripts.mipnerf_object_mesh import sample_mesh
from scripts.mipnerf_room_bench import TEST, accuracy, camera_pose, name
from scripts.observed_surface_bench import local_surface


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('room','run','fill','mesh','out'):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    xyz,_,poses,k,names,rgb=room_scene(a.room,a.run)
    cloud=pycolmap.Reconstruction(a.run/'sfm/0')
    images={x.name:x for x in cloud.images.values() if x.has_pose}
    assert set(images)==set(names) and not set(names)&set(map(name,TEST))
    for nm,cam in zip(names,poses):
        np.testing.assert_allclose(camera_pose(images[nm]),cam,atol=1e-6,rtol=1e-6)

    for count in (2,3):
        good=[p for p in cloud.points3D.values() if p.track.length()>=count and 0<=p.error<=1.15]
        points=np.stack([q.xyz for q in good])
        colors=np.stack([q.color for q in good]).astype('u1')
        np.savez_compressed(a.out/f'tracks-{count}.npz',points=points,colors=colors)
    patches=[]
    patch_colors=[]
    for nm,cam,photo in zip(names,poses,rgb):
        im=images[nm]
        valid=[cloud.points3D[q.point3D_id].xyz for q in im.points2D if q.has_point3D()
               and cloud.points3D[q.point3D_id].track.length()>=3
               and 0<=cloud.points3D[q.point3D_id].error<=1.15]
        if len(valid)<3:continue
        dep=render_depth(np.asarray(valid),cam,k,photo.shape[:2])
        uvs,z=local_surface(dep,max_edge_px=13,max_relative_span=.022)
        u,v=uvs.T
        if len(z):
            patches.append(camera_points(u,v,z,k)@cam[:3,:3].T+cam[:3,3])
            patch_colors.append(photo[v,u])
    p=np.concatenate(patches) if patches else np.empty((0,3))
    c=np.concatenate(patch_colors) if patches else np.empty((0,3),dtype='u1')
    np.savez_compressed(a.out/'track-patches.npz',points=p,colors=c)
    # Read evaluation reference only after all candidate points have been saved.
    (s,r,t),held=arrays(pycolmap.Reconstruction(a.room/'raw'),a.room/'raw',poses,names,k)
    with np.load(a.fill) as f: prev=f['points']
    with np.load(a.mesh) as f: mesh,_=sample_mesh(f['points'],f['colors'],f['triangles'])
    anchor=np.r_[xyz,prev,mesh]
    orig=[]
    for cam,photo,truth in held:
        base=render_depth(anchor@r.T*s+t,cam,k,photo.shape[:2])
        orig.append(np.isfinite(minimum_filter(base,3,mode='constant',cval=np.inf)))
    report={}
    for artifact in sorted(a.out.glob('*.npz')):
        with np.load(artifact) as f: p=f['points']
        by=[]
        for (cam,photo,truth),base in zip(held,orig):
            z=render_depth(p@r.T*s+t,cam,k,photo.shape[:2])
            d=minimum_filter(z,3,mode='constant',cval=np.inf)
            valid,agree=accuracy(d,truth)
            improved=~base&np.isfinite(d)
            by.append(dict(added=int(improved.sum()),correct=int((improved&agree).sum()),
                           incorrect=int((improved&valid&~agree).sum())))
        report[artifact.stem]=dict(points=len(p),**{k:sum(v[k] for v in by) for k in by[0]},by_camera=by)
    (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
