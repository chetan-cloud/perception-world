"""Measure if real-photo depth should take precedence over inferred fill; never alter source points."""
import argparse
import json
from pathlib import Path

import numpy as np
import pycolmap
from PIL import Image
from scipy.ndimage import minimum_filter
from perception.reconstruction.benchmark import fit_similarity, render_depth
from scripts.mipnerf_room_bench import TEST, accuracy, camera_pose, name, calibrated_pinhole, shape_k


def read(p, key):
    with np.load(p) as f: return f[key]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path)
    p.add_argument("--scene",choices=("room","kitchen"),required=True)
    opt=p.parse_args()
    root=opt.dataset
    if opt.scene=="room":
        d=root/'learned-depth-check'; run=d/'sweep-fifth-4675-rgb'
        core=run/'geometry.npz'
        with np.load(core) as f:
            names,k,poses=(f[q] for q in ('image_names','intrinsics','poses'))
            observed=np.r_[f['points'],f['fill']]
        learned=read(d/'sweep-fifth-4675-learned/s12-t40-v2-a0.npz','points')
        optical=read(d/'fifth-4675-dense-rgb-matches/two_pairs.npz','points')
        refpath=root/'raw'
        withheld=list(map(name,TEST))
        output=d/'dot-priority-ablation.json'
    else:
        run=root/'locked-run'; core=run/'geometry.npz'
        with np.load(core) as f:
            names,observed,poses=(f[q] for q in ('names','points','poses'))
        learned=read(run/'learned.npz','points')
        optical=read(run/'photo-matches.npz','points')
        refpath=root/'withheld'
        withheld=json.loads((root/'benchmark.json').read_text())['heldout']
        w,h,k=calibrated_pinhole(refpath/'cameras.bin')
        with Image.open(root/'inputs'/str(names[0])) as test:
            k=shape_k(k,test.width/w,test.height/h)
        output=run/'dot-priority-ablation.json'
    assert not set(names)&set(withheld)
    ref=pycolmap.Reconstruction(refpath)
    centers=np.stack([camera_pose(ref.find_image_with_name(str(n))) for n in names])[:,:3,3]
    s,R,t,_=fit_similarity(poses[:,:3,3],centers)
    per={}
    for nm in withheld:
        img=ref.find_image_with_name(nm)
        c=camera_pose(img)
        with Image.open(refpath/nm) as im: shape=(im.height,im.width)
        reference=np.array([ref.points3D[x.point3D_id].xyz for x in img.points2D if x.has_point3D()])
        truth=render_depth(reference,c,k,shape)
        def buf(p):
            return minimum_filter(render_depth(p@R.T*s+t,c,k,shape),3,mode='constant',cval=np.inf)
        base,prior,match=map(buf,(observed,learned,optical))
        variant0=np.where(np.isfinite(base),base,np.where(np.isfinite(prior),prior,match))
        variant1=np.where(np.isfinite(base),base,np.where(np.isfinite(match),match,prior))
        vr,b0=accuracy(variant0,truth)
        _,b1=accuracy(variant1,truth)
        shared_holes=~np.isfinite(base)&np.isfinite(prior)&np.isfinite(match)
        assert np.array_equal(np.isfinite(variant0),np.isfinite(variant1))
        per[nm]=dict(coverage=int(np.isfinite(variant0).sum()),image_pixels=variant0.size,
                     sparse_reference=int(vr.sum()),learned_first_agree=int(b0.sum()),
                     optical_first_agree=int(b1.sum()),reordered_pixels=int(shared_holes.sum()),
                     corrected=int((b1&~b0).sum()),regressed=int((b0&~b1).sum()))
    totals={k:sum(x[k] for x in per.values()) for k in next(iter(per.values()))}
    out=dict(scene=opt.scene,summary=totals,per_view=per)
    output.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
