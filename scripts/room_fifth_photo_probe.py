"""Rank replacements for the fifth photo without using any held-out image."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.check_generated_room_view import pairs


def examine(candidate,photo):
    a,b=pairs(candidate,photo)
    if len(a)<8:return 0,0.,0.
    f,ok=cv2.findFundamentalMat(a,b,cv2.FM_RANSAC,1.5,.995)
    if f is None or ok is None:return 0,0.,0.
    good=ok.ravel().astype(bool)
    q=a[good]
    if not len(q):return 0,0.,0.
    h,w=candidate.shape[:2]
    grid=np.unique(np.floor(q/[w/6,h/4]),axis=0)
    return int(good.sum()),float(good.mean()),float(len(grid)/24.)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("pool",type=Path);p.add_argument("report",type=Path)
    a=p.parse_args()
    names=sorted(a.pool.glob("*.JPG"))
    imgs={n.stem:np.array(Image.open(n).convert("RGB")) for n in names}
    fixed=("DSCF4667","DSCF4669","DSCF4670","DSCF4673")
    baseline="DSCF4676"
    scores=[]
    for n,img in imgs.items():
        if n in fixed:continue
        comparisons=[examine(img,imgs[j]) for j in fixed]
        valid=sum(count>=65 and tiles>=.30 for count,frac,tiles in comparisons)>=2
        # Prefer capture movement rather than an extra near-duplicate, but only
        # after two independent anchors provide a feasible match.
        distance=min(abs(int(n[4:])-int(j[4:])) for j in fixed)
        scores.append(dict(image=n,pairs=[dict(int_matches=k,match_consistency=f,grid_coverage=g)
                                          for k,f,g in comparisons],passes_overlap=valid,
                           capture_index_separation=distance))
    viable=[d for d in scores if d["passes_overlap"]]
    chosen=max(viable,key=lambda d:d["capture_index_separation"])["image"] if viable else None
    out=dict(fixed=list(fixed),old_fifth=baseline,proposed_fifth=chosen,candidates=scores)
    a.report.write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))

if __name__=="__main__":main()
