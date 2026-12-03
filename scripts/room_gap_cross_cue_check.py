"""Check if stereo fills close gaps near geometry supported by optical matches."""
import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree
from perception.reconstruction.benchmark import render_depth
from scripts.learned_depth_gap_loop import room_scene
from scripts.mipnerf_dense_loop import arrays
from scripts.mipnerf_object_mesh import sample_mesh
from scripts.mipnerf_room_bench import TEST, accuracy, name


def points(path):
    with np.load(path) as f:
        return f['points'],f['colors']


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('room','run','learned','mesh','rgb_match','stereo','out'):
        ap.add_argument(key,type=Path)
    a=ap.parse_args(); a.out.mkdir(exist_ok=True,parents=True)
    observed,_,poses,k,names,im=room_scene(a.room,a.run)
    if set(names)&set(map(name,TEST)):raise ValueError('A holdout was included in the source data')
    model,_=points(a.learned)
    rgb,col=points(a.rgb_match)
    with np.load(a.mesh) as f: mesh,_=sample_mesh(f['points'],f['colors'],f['triangles'])
    s_xyz,s_col=points(a.stereo)
    scale=np.median((observed-poses[2,:3,3])@poses[2,:3,2])
    if scale<=0:raise ValueError('Expected positive room scale')
    dist,ix=cKDTree(rgb).query(s_xyz,k=1,workers=2)
    color_err=abs(s_col.astype(float)-col[ix]).mean(1)
    fills={}
    for radius in (.003,.006,.012,.022):
        label=f'local_rgb_{round(radius*1000)}'
        good=(dist<=scale*radius)&(color_err<=21.)
        fills[label]=s_xyz[good]
        np.savez_compressed(a.out/(label+'.npz'),points=fills[label],colors=s_col[good])
    # Source-only geometry is locked before evaluation.
    (s,r,t),held=arrays(pycolmap.Reconstruction(a.room/'raw'),a.room/'raw',poses,names,k)
    seen=np.r_[observed,model,mesh,rgb]
    results={lab:dict(points=len(pts),added=0,agreed=0,disagreed=0) for lab,pts in fills.items()}
    for camera,image,truth in held:
        def render(p):
            return minimum_filter(render_depth(p@r.T*s+t,camera,k,image.shape[:2]),3,mode='constant',cval=np.inf)
        missing=~np.isfinite(render(seen))
        for label,xyz in fills.items():
            d=render(xyz)
            ref,ag=accuracy(d,truth)
            new=missing&np.isfinite(d)
            results[label]['added']+=int(new.sum())
            results[label]['agreed']+=int((new&ag).sum())
            results[label]['disagreed']+=int((new&ref&~ag).sum())
    (a.out/'report.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
