"""Prepare reproducible randomized virtual views inside the observed camera span."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter
from scipy.spatial.transform import Rotation,Slerp

from scripts.observed_surface_bench import paint,splat_rgb


def sample_camera(poses, seed):
    rng=np.random.default_rng(seed)
    i=int(rng.integers(0,len(poses)-1))
    fraction=float(rng.uniform(.25,.75))
    step=np.linalg.norm(poses[i+1,:3,3]-poses[i,:3,3])
    c=np.eye(4)
    c[:3,:3]=Slerp([0.,1.],Rotation.from_matrix(poses[i:i+2,:3,:3]))([fraction]).as_matrix()[0]
    c[:3,:3] = c[:3,:3] @ Rotation.from_euler("yx",rng.uniform(-2.5,2.5,size=2),degrees=True).as_matrix()
    c[:3,3]=(1-fraction)*poses[i,:3,3]+fraction*poses[i+1,:3,3]+rng.uniform(-.08,.08,3)*step
    return c,(i,i+1),fraction


def main():
    a=argparse.ArgumentParser(description=__doc__)
    for z in ("baseline","shadow","auto","out"):a.add_argument(z,type=Path)
    a.add_argument("--seeds",type=int,nargs="+",default=(101,378,670))
    o=a.parse_args()
    with np.load(o.baseline/"geometry.npz",allow_pickle=False) as f,np.load(o.shadow) as sh,np.load(o.auto) as au:
        p=np.concatenate((f["points"],f["fill"],sh["points"],au["points"]))
        rgb=np.concatenate((f["colors"],f["fill_colors"],sh["colors"],au["colors"]))
        poses,k,names=(f[x] for x in ("poses","intrinsics","image_names"))
    src=Image.open(o.baseline/"input_rgb"/names[0]);shape=(src.height,src.width)
    rows=[]
    for seed in o.seeds:
        camera,source,frac=sample_camera(poses,seed)
        r,z=paint(p,rgb,camera,k,shape)
        footprint=minimum_filter(z,size=3,mode="constant",cval=np.inf)
        mask=~np.isfinite(footprint)
        known=splat_rgb(r,z)
        preview=known.copy();preview[mask]=(255,0,221)
        root=o.out/f"random-{seed}";root.mkdir(parents=True,exist_ok=True)
        Image.fromarray(preview).save(root/"target-gaps.png")
        np.savez_compressed(root/"target-meta.npz",target_pose=camera,intrinsics=k,
                            mask=mask,known_rgb=known,depth=footprint)
        rows.append(dict(seed=seed,source_views=[str(names[i]) for i in source],
                         interpolation=frac, missing_fraction=float(mask.mean())))
    (o.out/"random-camera-plan.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(json.dumps(rows,indent=2))


if __name__=="__main__":main()
