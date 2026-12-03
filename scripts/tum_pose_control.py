"""Isolate depth from pose failures using recorded input poses, not sensor depths."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

from perception.reconstruction.benchmark import TUM_FR3_K
from scripts.mipnerf_room_bench import shape_k
from scripts.whole_rgb_baseline import dense_reconstruct


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    names=sorted(x.name for x in (a.fixture/"input_rgb").glob("*.png"))
    rgb=[np.array(Image.open(a.fixture/"input_rgb"/x).convert("RGB")) for x in names]
    with np.load(a.fixture/"measured.npz",allow_pickle=False) as f:
        poses=f["input_c2w"][[int(Path(n).stem) for n in names]]
    size=(320,240)
    downs=[np.array(Image.fromarray(x).resize(size,Image.Resampling.LANCZOS)) for x in rgb]
    h,w=rgb[0].shape[:2]
    k=shape_k(TUM_FR3_K,size[0]/w,size[1]/h)
    cloud,col,counts=dense_reconstruct(downs,poses,k,(.35,4.5),source_rgb=rgb)
    np.savez_compressed(a.out/"reconstruction.npz",points=cloud,colors=col,
                        camera_to_world=poses,image_names=names,pose_source="recorded_input_only")
    print("pose control",len(names),len(cloud),counts)

if __name__=="__main__":main()
