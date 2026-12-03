"""Evaluate the locked five-photo room pipeline on a different scene; no tuning."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter
from perception.reconstruction.benchmark import fit_similarity, render_depth
from scripts.learned_depth_gap_loop import infer, synthesize, prepare_votes, variants
from scripts.mipnerf_room_bench import calibrated_pinhole, camera_pose, shape_k, accuracy
from scripts.room_dense_gap_matches import compute
from scripts.whole_rgb_baseline import sfm, dense_reconstruct
from scripts.observed_surface_bench import complete


def test(fixture, model, out):
    import onnxruntime as ort
    import pycolmap
    spec=json.loads((fixture/'benchmark.json').read_text())
    src,reserved=spec['inputs'],spec['heldout']
    if len(set(src))!=5 or len(set(reserved))<2 or set(src)&set(reserved):
        raise ValueError('Need exactly five inputs and disjoint held-out photos')
    out.mkdir(parents=True,exist_ok=True)
    images=out/'input_rgb'
    images.mkdir(exist_ok=True)
    for name in src:
        shutil.copyfile(fixture/'inputs'/name, images/name)
    if set(x.name for x in images.iterdir())!=set(src):raise ValueError('Unexpected input image')
    # Public lens intrinsics are allowed. Do not open poses, tracks or held-out RGB.
    cw,ch,k=calibrated_pinhole(fixture/'withheld/cameras.bin')
    images_raw={n:np.array(Image.open(images/n).convert('RGB')) for n in src}
    h,w=images_raw[src[0]].shape[:2]
    k=shape_k(k,w/cw,h/ch)
    k_sfm=k.copy();k_sfm[:2,2]+=.5
    path=out/'geometry.npz'
    if not path.exists():
        names,poses,_,_,bounds=sfm(out,out,k_sfm)
        if len(names)!=5:raise ValueError(f'Could not register all five: {names}')
        print('all five registered',flush=True)
        original=[images_raw[n] for n in names]
        half=[np.array(Image.fromarray(pic).resize((w//2,h//2),Image.Resampling.LANCZOS)) for pic in original]
        dense,col,_=dense_reconstruct(half,poses,shape_k(k,(w//2)/w,(h//2)/h),bounds)
        more,more_col,_=complete(dense,poses,original,k)
        np.savez_compressed(path,points=np.r_[dense,more],colors=np.r_[col,more_col],poses=poses,names=names)
    with np.load(path) as f:
        names,poses,pts,col=(f[a] for a in ('names','poses','points','colors'))
    assert set(names)==set(src)
    photos=[images_raw[n] for n in names]
    raw_depth=[render_depth(pts,p,k,(h,w)) for p in poses]
    wide=[minimum_filter(a,3,mode='constant',cval=np.inf) for a in raw_depth]
    opt=ort.SessionOptions();opt.intra_op_num_threads=3;opt.inter_op_num_threads=1
    sess=ort.InferenceSession(str(model),opt,providers=['CPUExecutionProvider'])
    est=[infer(sess,p,518) for p in photos]
    prior,_=synthesize(photos,poses,k,raw_depth,est,12,True)
    stored=prepare_votes(photos,poses,k,raw_depth,prior,12)
    scale=float(np.median([np.median(d[np.isfinite(d)]) for d in raw_depth]))
    a,ac=variants(stored,.04,2,False,scale)
    print('locked learned fills',len(a),flush=True)
    optical=compute(poses,k,photos,wide)['two_pairs']
    print('locked two-pair fills',len(optical[0]),flush=True)
    np.savez_compressed(out/'learned.npz',points=a,colors=ac)
    np.savez_compressed(out/'photo-matches.npz',points=optical[0],colors=optical[1])
    # Only now read test RGB and pose/track reference.
    ref=pycolmap.Reconstruction(fixture/'withheld')
    poses_r=np.stack([camera_pose(ref.find_image_with_name(str(n))) for n in names])
    s,r,t,_=fit_similarity(poses[:,:3,3],poses_r[:,:3,3])
    rows={}
    for name in reserved:
        im=ref.find_image_with_name(name)
        photo=np.asarray(Image.open(fixture/'withheld'/name).convert('RGB'))
        camera=camera_pose(im)
        xyz=np.array([ref.points3D[p.point3D_id].xyz for p in im.points2D if p.has_point3D()])
        truth=render_depth(xyz,camera,k,photo.shape[:2])
        metrics={}
        accumulated=np.full(truth.shape,np.inf)
        for label,xyz in [('base',pts),('learned',a),('dense_rgb',optical[0])]:
            z=minimum_filter(render_depth(xyz@r.T*s+t,camera,k,photo.shape[:2]),3,mode='constant',cval=np.inf)
            new=~np.isfinite(accumulated)&np.isfinite(z)
            accumulated=np.where(new,z,accumulated)
            valid,agree=accuracy(accumulated,truth)
            metrics[label]=dict(coverage=int(np.isfinite(accumulated).sum()),
                agreed=int(agree.sum()),reference=int(valid.sum()),pixels=int(np.prod(truth.shape)),
                new=int(new.sum()),new_checks=int((new&valid).sum()),new_correct=int((new&agree).sum()))
        original_z, learned_z, optical_z = [
            minimum_filter(render_depth(data@r.T*s+t,camera,k,photo.shape[:2]),3,
                           mode='constant',cval=np.inf) for data in (pts,a,optical[0])]
        priority=np.where(np.isfinite(original_z),original_z,
                          np.where(np.isfinite(optical_z),optical_z,learned_z))
        assert np.array_equal(np.isfinite(accumulated),np.isfinite(priority))
        valid,agree=accuracy(priority,truth)
        metrics['photo_match_first']=dict(coverage=int(np.isfinite(priority).sum()),
            agreed=int(agree.sum()),reference=int(valid.sum()),pixels=int(np.prod(truth.shape)),
            new=0,new_checks=0,new_correct=0)
        rows[name]=metrics
    report={'spec':spec,'per_view':rows,'totals':{
        label:{k:sum(m[label][k] for m in rows.values()) for k in next(iter(rows.values()))[label]}
        for label in ('base','learned','dense_rgb','photo_match_first')}}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('fixture','model','out'):
        p.add_argument(arg,type=Path)
    arg=p.parse_args()
    test(arg.fixture,arg.model,arg.out)
