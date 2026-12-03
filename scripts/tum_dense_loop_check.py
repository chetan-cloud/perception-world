"""Check the five-photo loop against recorded depth, not sparse photo tracks."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter

from perception.reconstruction.benchmark import TUM_FR3_K, depth_regions, fit_similarity, render_depth
from scripts.mipnerf_room_bench import shape_k
from scripts.observed_surface_bench import complete, score
from scripts.whole_rgb_baseline import dense_reconstruct


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for q in ("fixture","baseline","out"):
        p.add_argument(q,type=Path)
    a=p.parse_args();a.out.mkdir(parents=True)
    with np.load(a.baseline/"reconstruction.npz") as f:
        original,sparse,poses,names=(f[j] for j in ("points","sparse_points","camera_to_world","image_names"))
    images=[np.array(Image.open(a.fixture/"input_rgb"/n).convert("RGB")) for n in names]
    small=[np.array(Image.fromarray(im).resize((320,240),Image.Resampling.LANCZOS)) for im in images]
    height,width=images[0].shape[:2]
    z=(sparse-poses[0,:3,3])@poses[0,:3,2]
    bounds=np.percentile(z[z>0],[5,97])*[.78,1.27]
    new,cs,_=dense_reconstruct(small,poses,shape_k(TUM_FR3_K,320/width,240/height),bounds,
                               matching_gamma=.5,matching_detail=.33,source_rgb=images)
    add,_,_=complete(new,poses,images,TUM_FR3_K,edge=12)
    np.savez_compressed(a.out/"depth_and_fill.npz",depth=new,fill=add)
    # Sensor data and held-out poses are only read after the model is written.
    with np.load(a.fixture/"measured.npz") as f:
        s,r,t,_=fit_similarity(poses[:,:3,3],f["input_c2w"][[int(Path(n).stem) for n in names],:3,3])
        truth,hold=(f[j] for j in ("heldout_depth_m","heldout_c2w"))
    def depth(p):
        m=p@r.T*s+t
        return np.stack([render_depth(m,c,TUM_FR3_K,d.shape) for c,d in zip(hold,truth)])
    b,n,d=(depth(p) for p in (original,new,add))
    g={}
    for r0 in (0,1):
        b0,n0,d0=(b,n,d) if not r0 else [minimum_filter(x,size=(1,3,3),mode="constant",cval=np.inf) for x in (b,n,d)]
        after=np.where(np.isfinite(n0),n0,d0)
        g[str(r0)]=dict(comparison=score(b0,n0,truth),completion=score(n0,after,truth))
        for j,key in enumerate(("interior","edges_and_invalid_neighbors")):
            mask=np.stack([depth_regions(d)[j] for d in truth])
            g[str(r0)][key]=score(n0,after,np.where(mask,truth,0))
    (a.out/"report.json").write_text(json.dumps(g,indent=2)+"\n")
    print(json.dumps(g,indent=2))


if __name__=="__main__":
    main()
