"""Render-only blur for localized objects without reference or identity evidence."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class PreviewEvidence:
    usable_reference: bool = False
    confident_identity: bool = False
    geometry_sufficient: bool = False

    def __post_init__(self):
        if any(type(v) is not bool for v in (self.usable_reference,self.confident_identity,
                                              self.geometry_sufficient)):
            raise ValueError("Evidence flags must be booleans")

    @property
    def display_sharp(self):
        return self.geometry_sufficient and (self.usable_reference or self.confident_identity)


def blur_uncertain_objects(rgb, labels, evidence=None, *, radius=8.):
    """Blur visible objects unless their geometry and identity evidence are sufficient.

    Labels > 0 are localized candidate objects, including provisional IDs.
    Label 0 is background; -1 is unassigned with no identifiable silhouette.
    Missing metadata means unavailable reference and unconfirmed identity.
    The supplied RGB, label buffer, and stored geometry are never modified.
    """
    rgb,labels=np.asarray(rgb),np.asarray(labels)
    if (rgb.ndim!=3 or rgb.shape[-1]!=3 or rgb.dtype!=np.uint8
            or labels.shape!=rgb.shape[:2] or not np.issubdtype(labels.dtype,np.integer)
            or (labels< -1).any() or not np.isfinite(radius) or radius<=0):
        raise ValueError("Expected uint8 RGB, integer labels at matching resolution, and positive radius")
    evidence={} if evidence is None else evidence
    if any(not isinstance(v,PreviewEvidence) for v in evidence.values()):
        raise ValueError("Expected a PreviewEvidence value per object ID")
    out=rgb.copy()
    effect=ImageFilter.GaussianBlur(radius)
    blurred={}
    unknown=PreviewEvidence()
    height,width=labels.shape
    pad=min(max(height,width),int(np.ceil(4*radius))) if radius<max(height,width) else max(height,width)
    for label in np.unique(labels[labels>0]):
        status=evidence.get(int(label),unknown)
        if status.display_sharp:
            continue
        ys,xs=np.nonzero(labels==label)
        y0,y1=max(0,int(ys.min())-pad),min(height,int(ys.max())+1+pad)
        x0,x1=max(0,int(xs.min())-pad),min(width,int(xs.max())+1+pad)
        area=np.s_[y0:y1,x0:x1]
        mask=labels[area]==label
        alpha=np.asarray(Image.fromarray(mask.astype(np.uint8)*255).filter(effect),float)
        # Normalize by the blurred mask so samples cannot bleed in from
        # background or a neighboring object, even at a touching silhouette.
        for c in range(3):
            premul=np.where(mask,rgb[area][...,c],0).astype(np.uint8)
            color=np.asarray(Image.fromarray(premul).filter(effect),float)
            average=np.divide(255*color,alpha,out=rgb[area][...,c].astype(float),where=alpha>0)
            out[area][...,c][mask]=np.rint(average[mask]).clip(0,255).astype(np.uint8)
        blurred[int(label)]=len(xs)
    return out,blurred


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path,help="Rendered RGB image")
    p.add_argument("labels",type=Path,help="Same-size visible object ID array (.npy)")
    p.add_argument("output",type=Path,help="New output PNG; never overwrites")
    p.add_argument("--evidence",type=Path,help="JSON mapping of object IDs to evidence flags")
    p.add_argument("--radius",type=float,default=8.)
    a=p.parse_args()
    if a.output.suffix.lower()!=".png":
        p.error("Output must be a new PNG file")
    raw=json.loads(a.evidence.read_text()) if a.evidence else {}
    evidence={int(k):PreviewEvidence(**v) for k,v in raw.items()}
    if len(evidence)!=len(raw) or any(k<=0 for k in evidence):
        p.error("Evidence keys must be unique positive object IDs")
    with Image.open(a.image) as im:
        rgb=np.asarray(im.convert("RGB"))
    out,stats=blur_uncertain_objects(rgb,np.load(a.labels,allow_pickle=False),evidence,radius=a.radius)
    with a.output.open("xb") as f:
        Image.fromarray(out).save(f,format="PNG")
    print(json.dumps({"blurred_object_pixels":stats}))


if __name__=="__main__":
    main()
