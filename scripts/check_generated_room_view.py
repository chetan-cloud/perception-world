"""Check whether generative inpainting preserves the requested camera and pixels."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import uniform_filter


def gray(rgb):
    return cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)


def pairs(a,b,region_a=None,region_b=None):
    extractor=cv2.SIFT_create(nfeatures=2200,contrastThreshold=.015)
    def features(img,mask):
        if mask is not None:
            mask=np.uint8(uniform_filter(mask.astype(float),size=7)>.72)*255
        return extractor.detectAndCompute(gray(img),mask)
    ka,da=features(a,region_a)
    kb,db=features(b,region_b)
    if da is None or db is None:return np.empty((0,2)),np.empty((0,2))
    bf=cv2.BFMatcher()
    back={m.queryIdx:m.trainIdx for m,n in bf.knnMatch(db,da,k=2) if m.distance<.79*n.distance}
    rr=[m for m,n in bf.knnMatch(da,db,k=2) if m.distance<.79*n.distance and back.get(m.trainIdx)==m.queryIdx]
    return (np.array([ka[m.queryIdx].pt for m in rr]).reshape(-1,2),
            np.array([kb[m.trainIdx].pt for m in rr]).reshape(-1,2))


def err(a,b,mask):
    return float(abs(a[mask].astype(float)-b[mask]).mean()) if mask.any() else None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("metadata","proposal","heldout","output"):p.add_argument(k,type=Path)
    o=p.parse_args();o.output.mkdir(parents=True,exist_ok=True)
    with np.load(o.metadata) as f:
        mask,known=f["mask"],f["known_rgb"]
    h,w=mask.shape
    gen=np.asarray(Image.open(o.proposal).convert("RGB").resize((w,h),Image.Resampling.LANCZOS))
    # Registration uses existing real-photo-colored anchors only, not the actual withheld photo.
    x,y=pairs(gen,known,region_b=~mask)
    fit=None
    if len(x)>=3:
        fit,ins=cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=3.,
                                           maxIters=3000,confidence=.995)
    if fit is None:
        ins=np.zeros((len(x),1),bool)
        fit=np.array([[1.,0.,0.],[0.,1.,0.]])
    count=int(ins.sum())
    inlier=np.asarray(ins).ravel().astype(bool)
    spread=(np.ptp(y[inlier],axis=0)/[w,h]).tolist() if count>1 else [0.,0.]
    aligned=cv2.warpAffine(gen,fit,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    # Ground-truth appearance and feature displacement are evaluation only from this point.
    truth=np.asarray(Image.open(o.heldout).convert("RGB"))
    u,v=pairs(gen,truth)
    shift=np.linalg.norm(u-v,axis=1)
    corrected=np.linalg.norm(u@fit[:,:2].T+fit[:,2]-v,axis=1)
    cv2.setNumThreads(2)
    simple=cv2.inpaint(known,np.uint8(mask)*255,5,cv2.INPAINT_TELEA)
    proposed=np.where(mask[:,:,None],aligned,known)
    report=dict(input_measured_anchor_matches=len(x),input_anchor_ransac_inliers=count,
                anchor_spread_fraction=spread,input_only_affine=fit.tolist(),
                matches_to_real_heldout=len(u),
                heldout_feature_shift_px_median=float(np.median(shift)) if len(u) else None,
                registered_feature_shift_px_median=float(np.median(corrected)) if len(u) else None,
                rgb_absolute_error_0_to_255={
                    "known_baseline":err(known,truth,~mask),"known_generated":err(gen,truth,~mask),
                    "holes_simple_2d_inpaint":err(simple,truth,mask),"holes_generated":err(gen,truth,mask),
                    "holes_registered_generation":err(aligned,truth,mask),
                },
                geometry_promoted=0,
                interpretation="Visual RGB candidate, not a calibrated new depth image.")
    Image.fromarray(proposed).save(o.output/"appearance-preview-only.png")
    panel=Image.new("RGB",(1460,1070),(13,18,24));d=ImageDraw.Draw(panel)
    big=ImageFont.truetype("DejaVuSans.ttf",34);small=ImageFont.truetype("DejaVuSans.ttf",22)
    d.text((18,13),"Generative room fill · camera alignment check",font=big,fill="white")
    d.text((18,62),"One synthetic view. No generated pixels were promoted to 3D points.",font=small,fill=(181,204,216))
    incomplete=known.copy();incomplete[mask]=(255,0,221)
    for i,(label,rgb) in enumerate((("Masked 3D input",incomplete),("Generated proposal",gen),
                                   ("Actual withheld photo",truth),("Generated only in gaps, anchors preserved",proposed))):
        x=18+(i%2)*722;y=112+(i//2)*474
        d.text((x,y),label,font=small,fill="white")
        im=Image.fromarray(rgb);im.thumbnail((700,434),Image.Resampling.LANCZOS)
        panel.paste(im,(x,y+31))
    panel.save(o.output/"Living room - generative alignment test.png")
    (o.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
