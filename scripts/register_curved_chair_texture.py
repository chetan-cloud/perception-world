"""Register optional chair appearance to guards from traced original geometry."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates, distance_transform_edt, binary_erosion
from scipy.optimize import least_squares


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('room',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    with np.load(a.room/'generation/target-meta.npz') as f: all_known,all_missing=f['known_rgb'],f['mask']
    with np.load(a.out/'chair-inferred-candidates.npz') as f: cloud,pix,crop=f['points'],f['pixels'],f['crop']
    x,y=pix.T;x0,y0,x1,y1=map(int,crop)
    s=np.s_[y0:y1,x0:x1]
    known=all_known[s];missing=all_missing[s]
    generated=np.asarray(Image.open(a.out/'proposal.png').convert('RGB').resize((x1-x0,y1-y0),Image.Resampling.LANCZOS))
    h,w=missing.shape
    original_gray=known@np.array([.299,.587,.114]);new_gray=generated@np.array([.299,.587,.114])
    gradient=np.hypot(*np.gradient(original_gray))
    areay,areax=np.where(binary_erosion(~missing,iterations=2)&(gradient>9))
    rng=np.random.default_rng(70)
    if len(areax)>2400:
        ids=rng.choice(len(areax),2400,replace=False);areax,areay=areax[ids],areay[ids]
    if len(areax)<120:raise ValueError("Not enough actual-appearance anchors.")
    center=np.array([w/2,h/2])
    def warp(xx,yy,par):
        X=xx-center[0];Y=yy-center[1]
        return (yy+par[1]+par[4]*X+par[5]*Y,xx+par[0]+par[2]*X+par[3]*Y)
    def residual(params):
        return map_coordinates(new_gray,warp(areax,areay,params),order=1,mode='nearest')-original_gray[areay,areax]
    best=None
    for sx,sy in [(0,0),(-5,0),(5,0),(0,-5),(0,5)]:
        opt=least_squares(residual,[sx,sy,0,0,0,0],bounds=([-12,-12,-.06,-.04,-.04,-.06],[12,12,.06,.04,.04,.06]),loss='soft_l1',f_scale=12)
        if best is None or opt.cost<best.cost:best=opt
    if np.median(abs(best.fun))>29:raise ValueError("Generated appearance failed registration against original-color anchors.")
    rgb=np.stack([map_coordinates(generated[:,:,i],warp(x-x0,y-y0,best.x),order=1,mode='nearest') for i in range(3)],axis=1)
    mask=np.zeros(all_missing.shape,bool);mask[y,x]=True
    if not np.all(all_missing[y,x]):raise ValueError("Patch would overwrite known pixels.")
    np.savez_compressed(a.out/'chair-appearance-only.npz',points=cloud,colors=rgb)
    after=all_known.copy();after[y,x]=rgb
    highlight=after.copy();highlight[y,x]=(.37*rgb+.63*np.array([92,233,173])).astype('u1')
    # A separate real photo is used for final evaluation only, never registration.
    actual=np.array(Image.open(a.room/'raw/DSCF4671.JPG').convert('RGB'))
    color_mae=float(abs(actual[y,x].astype(float)-rgb).mean())
    prior=distance_transform_edt(all_missing,return_distances=False,return_indices=True)
    base_color=all_known[prior[0,y,x],prior[1,y,x]]
    compare=float(abs(actual[y,x].astype(float)-base_color).mean())
    np.savez_compressed(a.out/'chair-nearby-texture.npz',points=cloud,colors=base_color)
    strongest=all_known.copy();strongest[y,x]=base_color
    report=dict(appearance_only=True,new_pixels=len(cloud),registration_anchors=len(areax),
                median_existing_rgb_luma_error=float(np.median(abs(best.fun))),
                target_view_withheld_color_mae=color_mae,nearest_real_color_mae=compare)
    (a.out/'texture-check.json').write_text(json.dumps(report,indent=2)+'\n')
    card=Image.new('RGB',(2*w+30,2*(h+25)+12),(17,24,32));draw=ImageDraw.Draw(card)
    for i,(lbl,img) in enumerate((('Before',all_known),('After: nearby real fabric texture',strongest),
                            ('Green: optional reconstructed surface',highlight),('Withheld real photo',actual))):
        u=10+(i%2)*(w+10);v=8+i//2*(h+25)
        draw.text((u,v),lbl,fill='white');card.paste(Image.fromarray(img[s]),(u,v+20))
    card.save(a.out/'Living room - curved chair fill.png')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
