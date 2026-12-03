"""Plan a small generative patch from gaps on an already meshed object."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_dilation, minimum_filter
from perception.reconstruction.benchmark import fit_similarity,render_depth
from scripts.mipnerf_object_mesh import sample_mesh


def main():
    a=argparse.ArgumentParser(description=__doc__)
    for n in ("baseline","mesh","reference","metadata","out"):a.add_argument(n,type=Path)
    o=a.parse_args();o.out.mkdir(parents=True,exist_ok=True)
    with np.load(o.baseline) as f:k,poses=f["intrinsics"],f["poses"]
    with np.load(o.reference) as f:centers,cam=f["centers"],f["cam"]
    with np.load(o.metadata) as f:gap,known=f["mask"],f["known_rgb"]
    s,r,t,_=fit_similarity(poses[:,:3,3],centers)
    with np.load(o.mesh/"objects.npz") as f:pts,tex,owner,tris=(f[n] for n in ("points","colors","owner","triangles"))
    objs=json.loads((o.mesh/"report.json").read_text())["mesh_instances"]
    best=None
    for obj in objs:
        fs=tris[owner[tris[:,0]]==obj["id"]]
        if len(fs)<70:continue
        ps,_=sample_mesh(pts,tex,fs)
        z=render_depth(ps@r.T*s+t,cam,k,gap.shape)
        z=minimum_filter(z,size=3,mode="constant",cval=np.inf)
        surface=np.isfinite(z)
        # Include small enclosed contours, but do not guess across a large free-air gap.
        near=binary_closing(surface,structure=np.ones((7,7),bool))|surface
        patch=gap&near
        count=int(patch.sum())
        if best is None or count>best[0]:best=(count,obj,patch,surface,z)
    if best is None or best[0]<20:raise RuntimeError("No suitable supported object patch")
    _,obj,patch,surface,z=best
    yy,xx=np.where(surface)
    h,w=gap.shape
    x0=max(0,xx.min()-34);x1=min(w,xx.max()+35)
    y0=max(0,yy.min()-31);y1=min(h,yy.max()+32)
    # Preserve an object-centered crop with surrounding observed context.
    stage=known.copy()
    stage[patch]=(255,0,221)
    # Unrelated missing geometry is not a generation target. Give it a neutral
    # color guide so the image tool distinguishes it from the selected mask.
    stage[gap&~patch]=(33,32,38)
    crop=(int(x0),int(y0),int(x1),int(y1))
    Image.fromarray(stage[y0:y1,x0:x1]).save(o.out/"object-target.png")
    np.savez_compressed(o.out/"patch-meta.npz",patch=patch,known_rgb=known,
                        surface=surface,depth=z,crop=crop)
    report=dict(object=obj["label"],instance_id=obj["id"],crop=crop,
                candidate_pixels=int(patch.sum()),supported_patch_pixels=int((patch&surface).sum()),
                source_footprint_pixels=int(surface.sum()))
    (o.out/"stage-report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
