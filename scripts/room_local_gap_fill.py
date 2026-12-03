"""Add source-local room gap points only near a depth-stable observed surface."""
import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap
from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter, uniform_filter
from perception.reconstruction.benchmark import render_depth
from scripts.learned_depth_gap_loop import room_scene, synthesize, prepare_votes
from scripts.mipnerf_dense_loop import arrays
from scripts.mipnerf_room_bench import accuracy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('room','run','learned','mesh','output'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    points,rgb,poses,k,names,photos=room_scene(a.room,a.run)
    reference=[render_depth(points,pose,k,photo.shape[:2]) for pose,photo in zip(poses,photos)]
    with np.load(a.learned/'relative-depth.npz') as f:
        local,_=synthesize(photos,poses,k,reference,f['depths'],12,edge_aware=True)
    votes=prepare_votes(photos,poses,k,reference,local,12)
    variants=[('strict',9,.018,.025,True),('local',16,.025,.035,True),('local_support',16,.025,.035,False)]
    picks={key:[] for key,*_ in variants}
    for prior,truth,prepared in zip(local,reference,votes):
        pos,col,tolerance,anchored,reject=prepared
        raw=np.isfinite(truth)
        wide=minimum_filter(truth,3,mode='constant',cval=np.inf)
        y,x=np.nonzero(~np.isfinite(wide)&np.isfinite(prior))
        if len(y)!=len(pos):raise ValueError('source vote arrays misaligned')
        dist=distance_transform_edt(~raw)[y,x]
        observed_fraction=uniform_filter(raw.astype('f4'),23)[y,x]
        zlow=minimum_filter(truth,23,mode='constant',cval=np.inf)[y,x]
        zhigh=maximum_filter(np.where(raw,truth,0),23,mode='constant',cval=0)[y,x]
        near=(zlow>0)&np.isfinite(zlow)&(zhigh>0)
        for label,distance,coherent,tol,reliable in variants:
            cross=tolerance<=tol
            if reliable:cross &= anchored
            ok=(near & ~reject & (dist<=distance) & (observed_fraction>=.06) &
                (zhigh-zlow<=coherent*prior[y,x]) &
                (prior[y,x]>=zlow*(1-coherent)) & (prior[y,x]<=zhigh*(1+coherent)) &
                cross.any(0) & ((tolerance<=.04).sum(0)<2))
            picks[label].append((pos[ok],col[ok]))
    merged={}
    for label,items in picks.items():
        p0,c0=(np.concatenate(seq) for seq in zip(*items))
        merged[label]=p0,c0
        np.savez_compressed(a.output/(label+'.npz'),points=p0,colors=c0)
    with np.load(a.learned/'s12-t40-v2-a0.npz') as f: baseline=f['points']
    with np.load(a.mesh) as f:
        from scripts.mipnerf_object_mesh import sample_mesh
        mesh,_=sample_mesh(f['points'],f['colors'],f['triangles'])
    # No evaluation images/depth loaded until all candidate geometry is sealed.
    (s,r,t),tests=arrays(pycolmap.Reconstruction(a.room/'raw'),a.room/'raw',poses,names,k)
    rows={label:[] for label in merged}
    for cam,im,truth in tests:
        def projection(cloud):
            z=render_depth(cloud@r.T*s+t,cam,k,im.shape[:2])
            return minimum_filter(z,3,mode='constant',cval=np.inf)
        seen=np.isfinite(projection(np.concatenate([points,baseline,mesh])))
        for label,(p0,_) in merged.items():
            z=projection(p0); valid,agree=accuracy(z,truth)
            added=(~seen)&np.isfinite(z)
            rows[label].append(dict(added=int(added.sum()),
                                    correct=int((added&agree).sum()),
                                    incorrect=int((added&valid&~agree).sum()),
                                    still_open=int((~seen&~added).sum())))
    report={label:dict(points=len(merged[label][0]),
                       **{key:sum(r[key] for r in ls) for key in ls[0]},per_view=ls)
            for label,ls in rows.items()}
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:{x:y for x,y in v.items() if x!='per_view'} for k,v in report.items()},indent=2))


if __name__=='__main__':
    main()
