"""Classify *remaining* room holes at published sparse tracks, for evaluation only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap
from scipy.ndimage import minimum_filter
from perception.reconstruction.benchmark import fit_similarity
from scripts.learned_depth_gap_loop import room_scene
from scripts.mipnerf_object_mesh import sample_mesh
from scripts.mipnerf_room_bench import TEST, camera_pose, name
from scripts.observed_surface_bench import paint, project


def assess(root, run, fill, mesh):
    pts, colors, poses, k, names, photos=room_scene(root,run)
    with np.load(fill) as f:
        pts=np.r_[pts,f['points']]
        colors=np.r_[colors,f['colors']]
    with np.load(mesh) as f:
        p,c=sample_mesh(f['points'],f['colors'],f['triangles'])
        pts=np.r_[pts,p]
        colors=np.r_[colors,c]
    ref=pycolmap.Reconstruction(root/'raw')
    in_images=[ref.find_image_with_name(str(n)) for n in names]
    in_ids=set(int(i.image_id) for i in in_images)
    source_cams=[camera_pose(i) for i in in_images]
    s,r,t,_=fit_similarity(poses[:,:3,3],np.stack(source_cams)[:,:3,3])
    scene=pts@r.T*s+t
    shape=photos[0].shape[:2]
    results={}
    for test in map(name,TEST):
        img=ref.find_image_with_name(test)
        cam=camera_pose(img)
        ids=[int(p.point3D_id) for p in img.points2D if p.has_point3D()]
        xyz=np.array([ref.points3D[i].xyz for i in ids])
        keep,uv,z=project(xyz,cam,k,shape)
        order=np.lexsort((z,uv[:,0]+uv[:,1]*shape[1]))
        _, first = np.unique((uv[:,0]+uv[:,1]*shape[1])[order],return_index=True)
        keep,uv=keep[order[first]],uv[order[first]]
        _,buf=paint(scene,colors,cam,k,shape)
        buf=minimum_filter(buf,3,mode='constant',cval=np.inf)
        lost=~np.isfinite(buf[uv[:,1],uv[:,0]])
        keep,uv=keep[lost],uv[lost]
        unmatched=xyz[keep]
        fov=np.zeros(len(keep),int)
        for sc in source_cams:
            ix,_,_=project(unmatched,sc,k,shape)
            fov[ix]+=1
        has_track=np.array([any(int(el.image_id) in in_ids for el in ref.points3D[ids[j]].track.elements)
                            for j in keep],dtype=bool)
        results[test]=dict(sparse_gaps=len(keep), outside_all_input_frames=int((fov==0).sum()),
            tracked_in_one_or_more_input=int(has_track.sum()),
            inside_input_frame_untracked=int(((fov>0)&~has_track).sum()),
            denominator='withheld published sparse locations whose final render is empty')
    keys=['sparse_gaps','outside_all_input_frames','tracked_in_one_or_more_input','inside_input_frame_untracked']
    return {'total':{k:sum(v[k] for v in results.values()) for k in keys},'per_view':results}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('room','run','fill','mesh','output'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    report=assess(a.room,a.run,a.fill,a.mesh)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
