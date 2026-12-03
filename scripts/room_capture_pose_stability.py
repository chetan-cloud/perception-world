"""Test whether one extra photo perturbs the four-camera RGB-only backbone."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from perception.reconstruction.benchmark import fit_similarity
from scripts.mipnerf_room_bench import calibrated_pinhole, shape_k
from scripts.whole_rgb_baseline import sfm
from PIL import Image


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("original","candidate","raw","output"):p.add_argument(key,type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True)
    results={}
    for name,run in (("original",a.original),("replacement",a.candidate)):
        with np.load(run/"geometry.npz",allow_pickle=False) as f:
            results[name]=(f["image_names"].astype(str).tolist(),f["poses"])
    common=[n for n in results["original"][0] if n in set(results["replacement"][0])]
    if len(common)!=4:raise ValueError("Expected exactly four fixed input views")
    inp=a.output/"input_rgb";inp.mkdir()
    for filename in common:shutil.copyfile(a.original/"input_rgb"/filename,inp/filename)
    calw,calh,k=calibrated_pinhole(a.raw/"cameras.bin")
    with Image.open(inp/common[0]) as im:w,h=im.size
    K=shape_k(k,w/calw,h/calh)
    K[:2,2]+=.5
    names,rig,*_=sfm(a.output,a.output,K)
    out=dict(backbone_registered=names,geometry_uses_holdout=False,comparisons={})
    if len(names)==4:
        for label,(candidate_names,cams) in results.items():
            matched=cams[[candidate_names.index(n) for n in names]]
            scale,r,t,res=fit_similarity(matched[:,:3,3],rig[:,:3,3])
            trace=np.trace((r@matched[:,:3,:3])@rig[:,:3,:3].transpose(0,2,1),axis1=1,axis2=2)
            degrees=np.rad2deg(np.arccos(np.clip((trace-1)/2,-1,1)))
            spread=float(np.ptp(rig[:,:3,3],axis=0).max())
            out["comparisons"][label]=dict(center_shift_median_over_backbone_span=float(np.median(res)/spread),
                                     rotation_drift_median_degrees=float(np.median(degrees)))
    (a.output/"report.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))


if __name__=="__main__":main()
