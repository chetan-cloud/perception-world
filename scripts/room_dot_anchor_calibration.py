"""Test input-only optical anchors as calibration for the inferred dot layer."""
import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap
from scipy.ndimage import minimum_filter
from perception.reconstruction.benchmark import render_depth
from scripts.learned_depth_gap_loop import room_scene, synthesize, prepare_votes, variants
from scripts.mipnerf_dense_loop import arrays
from scripts.mipnerf_room_bench import accuracy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('room','run','learned','optical','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    pts,_,poses,k,names,photos=room_scene(a.room,a.run)
    h,w=photos[0].shape[:2]
    with np.load(a.optical) as f: optical=f['points']
    with np.load(a.learned/'relative-depth.npz') as f: rel=f['depths']
    base_d=[render_depth(pts,c,k,(h,w)) for c in poses]
    opt_d=[render_depth(optical,c,k,(h,w)) for c in poses]
    scale=float(np.median([np.median(d[np.isfinite(d)]) for d in base_d]))
    optical_calibration=[np.where(np.isfinite(b),b,o) for b,o in zip(base_d,opt_d)]
    baseline,_=synthesize(photos,poses,k,base_d,rel,12,True)
    adjusted,_=synthesize(photos,poses,k,optical_calibration,rel,12,True)
    methods={}
    for label,depths,votes in (
            ('original',baseline,base_d),('real_anchor',adjusted,base_d),
            ('real_anchor_and_gate',adjusted,optical_calibration)):
        prep=prepare_votes(photos,poses,k,votes,depths,12)
        del depths
        pp,cc=variants(prep,.04,2,False,scale)
        methods[label]=pp
        np.savez_compressed(a.out/(label+'.npz'),points=pp,colors=cc)
    # Holdouts are not allowed to contribute to anchors or synthesis.
    (s,r,t),held=arrays(pycolmap.Reconstruction(a.room/'raw'),a.room/'raw',poses,names,k)
    out={m:dict(coverage=0,correct=0,wrong=0,ref=0,pixels=0) for m in methods}
    for pose,im,ref in held:
        def project(cloud):
            return minimum_filter(render_depth(cloud@r.T*s+t,pose,k,im.shape[:2]),3,mode='constant',cval=np.inf)
        base=project(pts)
        opt=project(optical)
        for label,cloud in methods.items():
            depth=project(cloud)
            # Raw data first, backed optical points second, inferred dots third.
            hit=np.where(np.isfinite(base),base,np.where(np.isfinite(opt),opt,depth))
            ok,yes=accuracy(hit,ref)
            row=out[label]
            row['coverage']+=int(np.isfinite(hit).sum())
            row['correct']+=int(yes.sum())
            row['wrong']+=int((ok&~yes&np.isfinite(hit)).sum())
            row['ref']+=int(ok.sum())
            row['pixels']+=int(ref.size)
    (a.out/'report.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
