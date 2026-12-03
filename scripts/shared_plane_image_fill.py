"""Experimental: register a generated texture to one conservative 3D planar patch."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import pycolmap
from PIL import Image, ImageDraw
from scipy.ndimage import minimum_filter, distance_transform_edt
from perception.reconstruction.benchmark import camera_points,fit_similarity,render_depth
from scripts.observed_surface_bench import project
from scripts.check_generated_room_view import pairs
from scripts.mipnerf_room_bench import accuracy,camera_pose


def plane(xyz, tolerance):
    """Find the dominant plane from photo-backed anchors only."""
    rng=np.random.default_rng(516)
    sample=xyz[rng.choice(len(xyz),min(2800,len(xyz)),replace=False)]
    triples=sample[rng.integers(len(sample),size=(560,3))]
    a,b,c=triples.transpose(1,0,2)
    n=np.cross(b-a,c-a)
    good=np.linalg.norm(n,axis=1)>1e-10
    n=n[good];a=a[good];n/=np.linalg.norm(n,axis=1)[:,None]
    dist=np.abs(sample@n.T-(n*a).sum(1))
    model=int((dist<tolerance).sum(0).argmax())
    selected=xyz[np.abs((xyz-a[model])@n[model])<tolerance]
    if len(selected)<len(xyz)*.30:
        raise ValueError('Patch does not contain a sufficiently dominant plane.')
    center=np.median(selected,axis=0)
    _,_,w=np.linalg.svd(selected-center,full_matrices=False)
    return center,w[-1],len(selected)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('room',type=Path);a.add_argument('out',type=Path)
    a.add_argument('--wider',action='store_true')
    a.add_argument('--stage',action='store_true')
    a.add_argument('--proposal',type=Path)
    a=a.parse_args()
    out=a.out; out.mkdir(exist_ok=True,parents=True)
    d=a.room/'generation'; src=d/'object-patch'
    with np.load(src/'patch-meta.npz') as f:
        requested,known,support,z,crop=(f[k] for k in ('patch','known_rgb','surface','depth','crop'))
    with np.load(d/'target-meta.npz') as f: gaps=f['mask']
    with np.load(d/'ref-cameras.npz') as f: cam,centers=f['cam'],f['centers']
    with np.load(a.room/'verified/geometry.npz') as f:
        k,poses,names=(f[m] for m in ('intrinsics','poses','image_names'))
        observed=np.r_[f['points'],f['fill']]
    h,w=z.shape
    finite=np.isfinite(z)&(z>0)
    yy,xx=np.where(support&finite&~gaps)
    raw_anchors=camera_points(xx,yy,z[yy,xx],k)
    scale=np.median(raw_anchors[:,2])
    origin,normal,count=plane(raw_anchors,.007*scale)
    keep=np.abs((raw_anchors-origin)@normal)<.008*scale
    plane_anchors=np.zeros(z.shape,bool);plane_anchors[yy[keep],xx[keep]]=True
    distance=distance_transform_edt(~plane_anchors)
    x0,y0,x1,y1=map(int,crop); sl=np.s_[y0:y1,x0:x1]
    if a.wider:
        # Larger appearance-only patch bounded by the plane footprint of real anchors.
        # Erode the footprint: reaching unseen gaps does not justify adding new edges.
        ay,ax=np.where(plane_anchors)
        hull=cv2.convexHull(np.c_[ax,ay].astype('i4'))
        inside=np.zeros(z.shape,'u1');cv2.fillConvexPoly(inside,hull,1)
        inside=cv2.erode(inside,np.ones((7,7),'u1')).astype(bool)
        allowed=np.zeros_like(inside);allowed[sl]=True
        target_mask=gaps&inside&allowed&(distance<=51)
        yy,xx=np.where(target_mask)
        ray=camera_points(xx,yy,np.ones(len(xx)),k)
        dz=(origin@normal)/(ray@normal)
        current=z[yy,xx]
        # Reject where the existing tabletop geometry or occlusion disagrees.
        keep=(dz>0)&np.isfinite(dz)&(~np.isfinite(current)|(abs(current-dz)<=.07*scale))
        yy,xx,ray,dz=yy[keep],xx[keep],ray[keep],dz[keep]
        old=ray*np.where(np.isfinite(z[yy,xx]),z[yy,xx],dz)[:,None]
        new=ray*dz[:,None]
    else:
        yy,xx=np.where(requested&gaps&finite&(distance<=16))
        old=camera_points(xx,yy,z[yy,xx],k)
        keep=np.abs((old-origin)@normal)<.023*scale
        yy,xx,old=yy[keep],xx[keep],old[keep]
        ray=camera_points(xx,yy,np.ones(len(xx)),k)
        new=ray*((origin@normal)/(ray@normal))[:,None]
    if len(old)<20:raise ValueError('Too few close and plane-compatible generated pixels')
    if not np.isfinite(new).all() or (new[:,2]<=0).any():raise ValueError('Non-physical ray intersection')
    if a.stage:
        wide_mask=np.zeros(z.shape,bool);wide_mask[yy,xx]=True
        context=known.copy()
        context[gaps&~wide_mask]=[27,32,37]
        context[wide_mask]=[255,0,221]
        Image.fromarray(context[sl]).save(out/'wider-image-target.png')
        print(json.dumps(dict(target_pixels=len(new),anchor_count=count,crop=crop.tolist())))
        return
    proposal=np.array(Image.open(a.proposal or src/'proposal.png').convert('RGB').resize((x1-x0,y1-y0),Image.Resampling.LANCZOS))
    x,y=pairs(proposal,known[sl],region_b=~gaps[sl])
    aff,ins=cv2.estimateAffinePartial2D(x,y,ransacReprojThreshold=2.5,maxIters=2000,confidence=.995)
    if aff is None or int(ins.sum())<20:raise ValueError('Generated texture did not register')
    reg=cv2.warpAffine(proposal,aff,(x1-x0,y1-y0),borderMode=cv2.BORDER_REFLECT_101)
    colors=reg[yy-y0,xx-x0]
    world=new@cam[:3,:3].T+cam[:3,3]
    old_world=old@cam[:3,:3].T+cam[:3,3]
    # Prefer actual photo color. Where photos disagree, leave a labeled generated
    # appearance candidate; never let generated colors influence geometry.
    scl,R,t,_=fit_similarity(poses[:,:3,3],centers)
    aligned=poses.copy(); aligned[:,:3,:3]=R@poses[:,:3,:3]
    aligned[:,:3,3]=poses[:,:3,3]@R.T*scl+t
    transformed=observed@R.T*scl+t
    obj=json.loads((src/'stage-report.json').read_text())['instance_id']
    assoc={2:obj}
    pstar=a.room/'object-mesh-final'
    info=json.loads((pstar/'report.json').read_text())
    assoc.update({r['input_view']:r['matched_instance'] for r in info['links'] if r['anchor_id']==obj})
    with np.load(pstar/'segmented-inputs.npz') as f: labels=f['labels']
    votes=np.full((len(world),len(poses),3),np.nan)
    for j,inst in assoc.items():
        ids,uv,dep=project(world,aligned[j],k,(h,w));u0,v0=uv.T
        dep_real=minimum_filter(render_depth(transformed,aligned[j],k,(h,w)),3,mode='constant',cval=np.inf)[v0,u0]
        accept=(labels[j][v0,u0]==inst)&np.isfinite(dep_real)&(abs(dep_real-dep)<=.025*dep)
        ph=np.array(Image.open(a.room/'verified/input_rgb'/names[j]).convert('RGB'))
        votes[ids[accept],j]=ph[v0[accept],u0[accept]]
    available=np.isfinite(votes[:,:,0]).sum(1)>=2
    photo_first=colors.copy(); preferred=np.flatnonzero(available)
    if len(preferred):
        sub=votes[preferred]
        med=np.nanmedian(sub,axis=1)
        agreement=np.sqrt(np.nansum((sub-med[:,None])**2,axis=2))
        good=(agreement.max(1)<=52)
        preferred=preferred[good]
        photo_first[preferred]=med[good].round().clip(0,255).astype('u1')
    source_flag=np.zeros(len(world),bool);source_flag[preferred]=True
    np.savez_compressed(out/'inferred-appearance-only.npz',points=world,colors=photo_first,
        generated_colors=colors,real_photo_color=source_flag,
        raw_hypothesis=old_world,plane_origin=origin@cam[:3,:3].T+cam[:3,3],plane_normal=cam[:3,:3]@normal)
    # Read real withheld evaluation data only after the patch has been saved.
    ref=pycolmap.Reconstruction(a.room/'raw')
    frame={}
    for fname in ('DSCF4668.JPG','DSCF4671.JPG','DSCF4674.JPG'):
        im=ref.find_image_with_name(fname);pose=camera_pose(im)
        xyz=np.array([ref.points3D[p.point3D_id].xyz for p in im.points2D if p.has_point3D()])
        truth=render_depth(xyz,pose,k,(h,w))
        rs=[]
        for p in (old_world,world):
            depth=minimum_filter(render_depth(p,pose,k,(h,w)),3,mode='constant',cval=np.inf)
            observed,agree=accuracy(depth,truth)
            rs.append(dict(overlap=int((observed&np.isfinite(depth)).sum()),agree=int(agree.sum())))
        frame[fname]=dict(unsmoothed=rs[0],shared_plane=rs[1])
    held_rgb=np.array(Image.open(a.room/'raw/DSCF4671.JPG').convert('RGB'))
    color_truth=held_rgb[yy,xx].astype(float)
    report=dict(appearance_only=True,real_texture_pixels=int(source_flag.sum()),
                generated_texture_pixels=int((~source_flag).sum()),
                color_mae_in_target_view=dict(generated_only=float(np.abs(colors.astype(float)-color_truth).mean()),
                      photo_first=float(np.abs(photo_first.astype(float)-color_truth).mean())),
                anchors=len(raw_anchors),dominant_plane_anchors=count,rendered_patch_pixels=len(new),
                registration_inliers=int(ins.sum()),median_plane_residual_before=float(np.median(abs((old-origin)@normal))/scale),
                median_plane_residual_after=float(np.median(abs((new-origin)@normal))/scale),withheld=frame)
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    color=known.copy();color[yy,xx]=photo_first
    mark=color.copy();mark[yy[~source_flag],xx[~source_flag]]=(.45*colors[~source_flag]+.55*np.array([94,230,180])).astype('u1')
    panels=[('Before: partial tabletop',known),('After: inferred fill, unchanged originals',color),
            ('Green: generated texture on the shared plane',mark),
            ('Held-out photograph, used only for evaluation',np.array(Image.open(a.room/'raw/DSCF4671.JPG').convert('RGB')))]
    sheet=Image.new('RGB',(2*(x1-x0)+36,2*(y1-y0+28)+20),(20,26,35))
    dr=ImageDraw.Draw(sheet)
    for i,(label,image) in enumerate(panels):
        x=12+(i%2)*(x1-x0+12);y=8+i//2*(y1-y0+28)
        dr.text((x,y),label,fill='white');sheet.paste(Image.fromarray(image[sl]),(x,y+21))
    # Write uncompressed and encode in a fresh process to avoid COLMAP/Pillow zlib collisions.
    sheet.save(out/'preview.ppm')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
