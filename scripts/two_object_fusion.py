"""Independent measured RGB-D replay with two adjacent printed sheets."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from scripts.cabinet_object_fusion import replay

# Conservative interiors from the three input images, not the holdouts.
LEFT = (
    ((12,140),(104,136),(96,171),(10,171)),
    ((12,140),(104,135),(96,170),(10,171)),
    ((12,139),(104,134),(96,170),(10,170)),
)
RIGHT = (
    ((83,187),(227,185),(247,235),(57,235)),
    ((83,187),(227,185),(247,235),(57,235)),
    ((83,186),(227,184),(247,235),(57,235)),
)


def labels(i):
    out=Image.new("I",(640,480),-1)
    d=ImageDraw.Draw(out)
    for poly,n in ((LEFT[i],(101,2,7)[i]),(RIGHT[i],(102,7,2)[i])):
        d.polygon([(2*x,2*y) for x,y in poly],fill=n)
    return np.asarray(out)[None]


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture",type=Path)
    p.add_argument("--normal-method",choices=("cross","plane"),default="plane")
    p.add_argument("--separate-identity",action="store_true")
    a=p.parse_args()
    r=replay(a.fixture,normal_method=a.normal_method,labels=labels,frame_ids=[30,36,42,33,39,45],
             objects={"left_sheet":101,"right_sheet":102},separate_identity=a.separate_identity)
    print(json.dumps(r,indent=2))
