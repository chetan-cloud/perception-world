"""Diagnostic upper bound: provide sparse sensor anchors in input photos only."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from perception.reconstruction.benchmark import TUM_FR3_K, camera_points


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--spacing",type=int,default=16)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    names=sorted(x.name for x in (a.fixture/"input_rgb").glob("*.png"))
    indices=[int(Path(n).stem) for n in names]
    # Explicit control. Only these two input keys are used; held-out depth is never read here.
    with np.load(a.fixture/"measured.npz",allow_pickle=False) as f:
        pose,z=f["input_c2w"][indices],f["input_depth_m"][indices]
    cloud=[];cols=[]
    for i,(d,cam,n) in enumerate(zip(z,pose,names)):
        rgb=np.asarray(Image.open(a.fixture/"input_rgb"/n).convert("RGB"))
        y,x=np.indices(d.shape)
        valid=np.isfinite(d)&(d>0)&(x%a.spacing==(i*5)%a.spacing)&(y%a.spacing==(i*7)%a.spacing)
        cp=camera_points(x[valid],y[valid],d[valid],TUM_FR3_K)
        cloud.append(cp@cam[:3,:3].T+cam[:3,3])
        cols.append(rgb[valid])
    np.savez_compressed(a.out/"reconstruction.npz",points=np.concatenate(cloud),colors=np.concatenate(cols),
                        camera_to_world=pose,image_names=names,pose_source="recorded",
                        depth_source="sparse_sensor_input_diagnostic_only")
    print("diagnostic input-only sensor samples",list(map(len,cloud)))

if __name__=="__main__":main()
