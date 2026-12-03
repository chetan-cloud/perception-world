"""Replay the original Mip-NeRF 360 room, adding two RGB input views."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, minimum_filter

from perception.reconstruction.benchmark import fit_similarity, render_depth
from scripts.whole_rgb_baseline import sfm, dense_reconstruct
from scripts.observed_surface_bench import complete, paint, splat_rgb


SEED_HASHES = {
    4667: '7ed96da2b9f3be3ca4b8f754cef3b2fa998b7e32c82275324a70eb84b8278049',
    4670: '64fbb7497cd8c9ff088f211653cf84e98fccfc55f8c46252bd5d479fce9546d3',
    4673: '224c33a78a3836f1f04116a67e0911f6f70536e9b8fb840965a90d8c5e19b924',
}
INPUTS = (4667, 4669, 4670, 4673, 4676)
TEST = (4668, 4671, 4674)


def name(i):
    return f'DSCF{i}.JPG'


def shape_k(k, sx, sy):
    # Intrinsics here use integer pixel centers (subtract COLMAP's half pixel once).
    adjusted = k.copy()
    adjusted[:2] = np.array([[sx],[sy]]) * adjusted[:2]
    adjusted[:2,2] += np.array([sx-1,sy-1])*.5
    return adjusted


def calibrated_pinhole(camera_file):
    """Read the one published PINHOLE camera, not reference poses or points."""
    count, _, model, width, height, fx, fy, cx, cy = struct.unpack(
        "<QiiQQdddd", camera_file.read_bytes())
    if count != 1 or model != 1 or min(width,height,fx,fy) <= 0:
        raise ValueError("Expected the published room PINHOLE calibration")
    return width,height,np.array([[fx,0,cx-.5],[0,fy,cy-.5],[0,0,1.]])


def camera_pose(img):
    r,t = np.split(img.cam_from_world().matrix(),[3],axis=1)
    pose=np.eye(4)
    pose[:3,:3]=r.T
    pose[:3,3]=(-r.T@t).ravel()
    return pose


def accuracy(pred, ref):
    visible=np.isfinite(ref)
    agree=np.zeros_like(visible)
    agree[visible]=(abs(pred[visible]-ref[visible])<=.02*ref[visible])
    return visible,agree


def draw_preview(out, ref, raw, filled, rz, fz, simple, after, sample):
    seen = np.isfinite(fz)
    s = gaussian_filter(seen.astype(float),14)
    blur = np.stack([gaussian_filter(filled[:,:,i] * seen.astype(float),14)
                     for i in range(3)], axis=2) / np.maximum(s[:,:,None],1e-7)
    a = .44*np.clip(s/.18,0,1)[:,:,None]
    blurred = np.where(seen[:,:,None],filled,blur*a+(1-a)*np.array([19,21,27])).astype('uint8')
    panel_image=[[ref, sample],[raw,blurred],[splat_rgb(raw,rz),splat_rgb(filled,fz)]]
    titles=[["Actual withheld photo","One of the three original inputs"],
            ["Raw reconstruction","Visible-surface fill + blur"],
            ["Raw reconstruction, larger dots","Visible-surface fill, larger dots"]]
    h,w=ref.shape[:2]
    card=Image.new("RGB",(w*2+48,h*3+225),(14,17,24))
    d=ImageDraw.Draw(card)
    title=ImageFont.truetype("DejaVuSans.ttf",31)
    body=ImageFont.truetype("DejaVuSans.ttf",22)
    d.text((16,12),"Original living room: five-photo test",fill="white",font=title)
    d.text((16,54),f"Sparse reference agreement (larger dots): {simple:.1%} → {after:.1%}",fill=(190,202,225),font=body)
    for v,row in enumerate(panel_image):
        for u,panel in enumerate(row):
            x=16+(w+16)*u
            y=102+(h+40)*v
            d.text((x,y),titles[v][u],fill="white",font=body)
            card.paste(Image.fromarray(panel),(x,y+29))
    d.text((16,h*3+199),"Blur adds no depth. Sparse reference is not measured ground truth.",
           fill=(190,202,225),font=body)
    card.save(out)


def main():
    import pycolmap as c
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path,help="Room JPEGs (images_4) and published COLMAP binaries.")
    p.add_argument("out",type=Path)
    p.add_argument("--fifth-input",type=int,default=INPUTS[-1])
    p.add_argument("--photos",type=Path,help="Optional RGB candidate pool; the sparse reference remains in RAW")
    o=p.parse_args()
    o.out.mkdir(parents=True)
    input_dir=o.out/'input_rgb'
    input_dir.mkdir()
    inputs=(*INPUTS[:-1],o.fifth_input)
    if len(set(inputs))!=5 or not set(inputs).isdisjoint(TEST):
        raise ValueError("The fifth image must be distinct from the other inputs and every withheld view")
    for i in inputs:
        path=(o.photos or o.raw)/name(i)
        if i in SEED_HASHES and hashlib.sha256(path.read_bytes()).hexdigest()!=SEED_HASHES[i]:
            raise ValueError(f"The original Colab photo {path.name} failed its checksum")
        shutil.copyfile(path,input_dir/path.name)
    # Use only published intrinsics during inference, not its poses or depth.
    cal_w,cal_h,base_k = calibrated_pinhole(o.raw/"cameras.bin")
    images = [np.asarray(Image.open(input_dir/name(n)).convert("RGB")) for n in inputs]
    h,w=images[0].shape[:2]
    k=shape_k(base_k,w/cal_w,h/cal_h)
    sfm_k=k.copy()
    sfm_k[:2,2]+=.5
    names,poses,_,_,bounds=sfm(o.out,o.out,sfm_k)
    if len(names)!=len(inputs):
        raise RuntimeError(f'Only {len(names)} of 5 input views registered')
    assert tuple(names)==tuple(sorted(map(name,inputs)))
    ws,hs = w//2,h//2
    small=[np.asarray(Image.fromarray(rgb).resize((ws,hs),Image.Resampling.LANCZOS)) for rgb in images]
    pts,colors,view_counts=dense_reconstruct(small,poses,shape_k(k,ws/w,hs/h),bounds)
    fill,fill_colors,fill_stats=complete(pts,poses,images,k)
    np.savez_compressed(o.out/'geometry.npz',points=pts,colors=colors,fill=fill,fill_colors=fill_colors,
                        poses=poses,intrinsics=k,image_names=names)
    # Only now open the pose/point reference and withheld RGB pixels for evaluation.
    ref=c.Reconstruction(o.raw)
    eval_input_poses=np.stack([camera_pose(ref.find_image_with_name(i)) for i in names])
    scale,r,t,res=fit_similarity(poses[:,:3,3],eval_input_poses[:,:3,3])
    pose_angles=np.rad2deg(np.arccos(np.clip((np.trace(
        (r @ poses[:,:3,:3]) @ eval_input_poses[:,:3,:3].transpose(0,2,1),
        axis1=1,axis2=2)-1)*.5,-1,1)))
    all_pts=np.concatenate((pts,fill))
    all_colors=np.concatenate((colors,fill_colors))
    by_view=[]
    for i in TEST:
        im=ref.find_image_with_name(name(i))
        cam_pose=camera_pose(im)
        observed=np.array([ref.points3D[point.point3D_id].xyz for point in im.points2D if point.has_point3D()])
        rr=render_depth(observed,cam_pose,k,(h,w))
        raw, rz=paint(pts@r.T*scale+t,colors,cam_pose,k,(h,w))
        filled, fz=paint(all_pts@r.T*scale+t,all_colors,cam_pose,k,(h,w))
        rgb=np.asarray(Image.open(o.raw/name(i)).convert("RGB"))
        row=dict(image=name(i))
        for radius in (0,1):
            z0,z1=(rz,fz) if not radius else tuple(minimum_filter(x,size=3,mode='constant',cval=np.inf) for x in (rz,fz))
            valid,b=accuracy(z0,rr)
            _,a=accuracy(z1,rr)
            row[str(radius)]=dict(reference_pixels=int(valid.sum()),
                raw_agree=int(b.sum()),fill_agree=int(a.sum()),
                prior_correct_lost=int((b&~a).sum()),
                raw_render_pixels=int(np.isfinite(z0).sum()),fill_render_pixels=int(np.isfinite(z1).sum()))
        common=np.isfinite(rz)&np.isfinite(fz)
        row['same_pixels_rgb_mae']=[float(abs(x[common].astype(float)-rgb[common]).mean())
                                   for x in (raw,filled)]
        by_view.append(row)
        if i==TEST[1]:
            view=(rgb,raw,filled,rz,fz)
    totals={}
    for radius in ('0','1'):
        sums={key:sum(v[radius][key] for v in by_view) for key in by_view[0][radius]}
        totals[radius]=dict(**sums,raw_fraction=sums['raw_agree']/sums['reference_pixels'],
                            filled_fraction=sums['fill_agree']/sums['reference_pixels'])
    data=dict(input_names=names, raw_points=len(pts),fill_points=len(fill),
              input_center_median_error_reference_units=float(np.median(res)),
              input_rotation_median_error_degrees=float(np.median(pose_angles)),
              by_view=by_view,dense_counts=view_counts,fill_counts=fill_stats,totals=totals)
    (o.out/'report.json').write_text(json.dumps(data,indent=2)+'\n')
    g=totals['1']
    draw_preview(o.out/'original-living-room-five-photo-test.png',*view,
                 g['raw_fraction'],g['filled_fraction'],images[2])
    print(json.dumps(data,indent=2))


if __name__=='__main__':
    main()
