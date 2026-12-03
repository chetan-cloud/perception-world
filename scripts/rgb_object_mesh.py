"""Run instance-constrained meshing on any compatible posed RGB capture."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

from scripts.mipnerf_object_mesh import mesh_scene


def main():
    import onnxruntime as ort
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("model","photos","reconstruction","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--intrinsics",type=Path,help="3x3 calibration NPY if not embedded in reconstruction")
    a=p.parse_args()
    with np.load(a.reconstruction,allow_pickle=False) as f:
        xyz,names=f["points"],f["image_names"]
        poses=f["poses"] if "poses" in f else f["camera_to_world"]
        k=np.load(a.intrinsics,allow_pickle=False) if a.intrinsics else f["intrinsics"]
    images=[np.array(Image.open(a.photos/n).convert("RGB")) for n in names]
    opt=ort.SessionOptions();opt.intra_op_num_threads=2
    session=ort.InferenceSession(str(a.model),sess_options=opt,providers=["CPUExecutionProvider"])
    (v,c,ids,tri,src),masks,det,links,anchor=mesh_scene(xyz,images,poses,k,session)
    np.savez_compressed(a.output,points=v,colors=c,owner=ids,triangles=tri,source=src,labels=masks)
    result=dict(photos=len(images),anchor=str(names[anchor]),detections=det,links=len(links),
                mesh_objects=int(np.unique(ids).size),triangles=len(tri))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
