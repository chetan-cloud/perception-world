"""Validate a generated floor texture without turning it into measured geometry."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from scripts.check_generated_room_view import pairs,err


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('room',type=Path);p.add_argument('patch',type=Path)
    a=p.parse_args()
    with np.load(a.room/'generation/target-meta.npz') as f: known,holes=f['known_rgb'],f['mask']
    with np.load(a.patch/'floor-candidate.npz') as f: dp,pixels,mask=f['points'],f['pixels'],f['mask']
    h,w=mask.shape
    gen=np.array(Image.open(a.patch/'proposal.png').convert('RGB').resize((w,h),Image.Resampling.LANCZOS))
    x,y=pairs(gen,known,region_b=~holes)
    M,ins=cv2.estimateAffinePartial2D(x,y,ransacReprojThreshold=2.,confidence=.995,maxIters=4500)
    if M is None or int(ins.sum())<24:
        raise ValueError('No trustworthy same-camera image registration')
    aligned=cv2.warpAffine(gen,M,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    u,v=pixels.T
    rgb=aligned[v,u]
    np.savez_compressed(a.patch/'inferred-floor-appearance.npz',points=dp,colors=rgb)
    before=known.copy();baseline=cv2.inpaint(known,np.uint8(holes)*255,5,cv2.INPAINT_TELEA)
    np.savez_compressed(a.patch/'inferred-floor-texture-transfer.npz',points=dp,colors=baseline[v,u])
    after=known.copy();after[v,u]=rgb
    transfer=known.copy();transfer[v,u]=baseline[v,u]
    signal=transfer.copy();signal[v,u]=(.42*baseline[v,u]+.58*np.array([94,230,180])).astype('u1')
    actual=np.array(Image.open(a.room/'raw'/'DSCF4671.JPG').convert('RGB'))
    report=dict(appearance_only=True,geometry_promoted=0,target_pixels=len(rgb),registration_inliers=int(ins.sum()),
                generated_rgb_mae=err(after,actual,mask),simple_2d_rgb_mae=err(baseline,actual,mask),
                registration_median_px=float(np.median(np.linalg.norm(x[ins[:,0].astype(bool)]@M[:,:2].T+M[:,2]-y[ins[:,0].astype(bool)],axis=1))))
    (a.patch/'eval.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    card=Image.new('RGB',(2*600+36,2*438+15),(20,26,35));dr=ImageDraw.Draw(card)
    for i,(title,f) in enumerate([('Before',before),('After: stronger texture transfer on one floor plane',transfer),
           ('Green: inferred floor/rug layer',signal),('Real withheld photograph, evaluation only',actual)]):
        x0=12+i%2*612;y0=8+i//2*438
        dr.text((x0,y0),title,fill='white')
        im=Image.fromarray(f);im.thumbnail((600,405));card.paste(im,(x0,y0+21))
    card.save(a.patch/'Living room - floor and rug fill.png')


if __name__=='__main__':main()
