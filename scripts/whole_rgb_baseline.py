"""CPU whole-capture reconstruction from calibrated RGB, with withheld depth scoring."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from perception.reconstruction.benchmark import TUM_FR3_K, fit_similarity, render_depth


def sfm(root, out, k=TUM_FR3_K):
    import pycolmap as c

    db=out/"sfm.db"
    maps=out/"sfm"
    maps.mkdir()
    params=",".join(str(v) for v in (k[0,0],k[1,1],k[0,2],k[1,2]))
    c.extract_features(db,root/"input_rgb",camera_mode=c.CameraMode.SINGLE,
                       reader_options=c.ImageReaderOptions(camera_model="PINHOLE",camera_params=params),
                       extraction_options=c.FeatureExtractionOptions(num_threads=4),device=c.Device.cpu)
    c.match_exhaustive(db,matching_options=c.FeatureMatchingOptions(num_threads=4),device=c.Device.cpu)
    cfg=c.IncrementalPipelineOptions(num_threads=4,random_seed=7,ba_refine_focal_length=False,
                                     ba_refine_extra_params=False,min_model_size=4)
    cfg.mapper.init_min_tri_angle=4.
    models=c.incremental_mapping(db,root/"input_rgb",maps,options=cfg)
    if not models:
        raise RuntimeError("RGB images produced no coherent calibrated camera map")
    m=max(models.values(),key=lambda x:x.num_reg_images())
    rows=sorted((x.name,x.cam_from_world().matrix()) for x in m.images.values() if x.has_pose)
    names=[x[0] for x in rows]
    w2c=np.stack([x[1] for x in rows])
    r=w2c[:,:,:3]
    poses=np.tile(np.eye(4),(len(r),1,1))
    poses[:,:3,:3]=r.transpose(0,2,1)
    poses[:,:3,3]=-np.einsum("nij,ni->nj",r,w2c[:,:,3])
    xyz=np.stack([v.xyz for v in m.points3D.values()])
    rgbs=np.stack([v.color for v in m.points3D.values()]).astype(np.uint8)
    sparse_z=(xyz-poses[0,:3,3])@poses[0,:3,2]
    valid=sparse_z[sparse_z>0]
    near,far=np.percentile(valid,[5,97])*[.78,1.27]
    return names,poses,xyz,rgbs,(near,far)


def local_contrast_details(gray, *, noise=.015):
    """Noise-limited contrast signal used for geometry, never for output color."""
    import cv2

    residual = gray - cv2.blur(gray, (7, 7))
    energy = cv2.blur(residual * residual, (7, 7))
    return .10 * np.clip(residual / np.sqrt(energy + noise**2), -2.5, 2.5)


def original_rgb_grid(photo, shape):
    """Nearest actual full-resolution pixel at each resized pixel center."""
    h,w=shape
    yy=np.minimum(((np.arange(h)+.5)*photo.shape[0]/h).astype(int),photo.shape[0]-1)
    xx=np.minimum(((np.arange(w)+.5)*photo.shape[1]/w).astype(int),photo.shape[1]-1)
    return photo[yy[:,None],xx[None,:]]


def dense_reconstruct(images,poses,k,bounds,*,steps=96,max_points=100000,matching_gamma=1.,
                      matching_detail=0., source_rgb=None):
    import cv2

    cv2.setNumThreads(2)
    gray=np.stack([cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255 for rgb in images])
    if not 0 < matching_gamma <= 1:
        raise ValueError("Matching gamma must be in (0,1]")
    if matching_gamma != 1.:
        gray **= matching_gamma
    if not 0 <= matching_detail <= 1:
        raise ValueError("Detail weight must be in [0,1]")
    details = [local_contrast_details(g) for g in gray] if matching_detail else None
    h,w=gray.shape[1:]
    if source_rgb is not None and len(source_rgb)!=len(images):
        raise ValueError("One original RGB frame is required per posed image")
    y,x=np.indices((h,w))
    rays=np.stack((x,y,np.ones_like(x)),axis=-1)@np.linalg.inv(k).T
    zvals=1/np.linspace(1/bounds[0],1/bounds[1],steps)
    mid=float(np.sqrt(bounds[0]*bounds[1]))
    centers=poses[:,:3,3]
    candidates,depths=[],[]
    for i,(g,pose) in enumerate(zip(gray,poses)):
        dist=np.linalg.norm(centers-centers[i],axis=1)
        others=[int(j) for j in np.argsort(abs(dist-.085*mid),kind="stable")
                if dist[j]>.018*mid][:5]
        if len(others)<2:
            raise ValueError("Capture does not provide two baseline views per frame")
        candidates.append(others)
        transforms=[]
        for j in others:
            pr=poses[j,:3,:3].T
            a=rays@(k @ pr @ pose[:3,:3]).T
            b=k@pr@(pose[:3,3]-poses[j,:3,3])
            transforms.append((a,b,gray[j],details[j] if details is not None else None))
        cost=np.full((steps,h,w),np.inf,np.float32)
        for zi,z in enumerate(zvals):
            best=np.full((h,w),np.inf,np.float32); second=best.copy()
            for a,b,source,source_detail in transforms:
                proj=a*z+b
                uv=np.divide(proj[:,:,:2],proj[:,:,2,None],out=np.full_like(proj[:,:,:2],-1),
                             where=proj[:,:,2,None]>1e-7)
                u,v=uv.transpose(2,0,1).astype(np.float32)
                moved=cv2.remap(source,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
                ok=(u>=2)&(u<w-2)&(v>=2)&(v<h-2)
                err=abs(g-moved)
                if details is not None:
                    moved_detail=cv2.remap(source_detail,u,v,cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_CONSTANT)
                    err=(1-matching_detail)*err+matching_detail*abs(details[i]-moved_detail)
                err=cv2.blur(err,(7,7))
                err[cv2.blur(ok.astype(np.float32),(7,7))<.99]=np.inf
                second=np.where(err<best,best,np.minimum(second,err))
                best=np.minimum(best,err)
            cost[zi]=.5*(best+second)
        winner=cost.argmin(axis=0)
        best=cost[winner,y,x]
        cost[abs(np.arange(steps)[:,None,None]-winner[None])<=2]=np.inf
        alternate=cost.min(axis=0)
        texture=cv2.blur(abs(g-cv2.blur(g,(5,5))),(7,7))
        ok=(winner>0)&(winner<steps-1)&(best<.045)&(texture>.012)&(alternate>best+.0025)
        depths.append(np.where(ok,zvals[winner],np.nan))
    points,colors=[],[]
    for i,(d,pose,rgb) in enumerate(zip(depths,poses,images)):
        ok=np.isfinite(d)
        world=(rays[ok]*d[ok,None])@pose[:3,:3].T+pose[:3,3]
        support=np.zeros(len(world),int)
        for j in candidates[i]:
            q=(world-centers[j])@poses[j,:3,:3]
            p=q@k.T
            uv=np.divide(p[:,:2],p[:,2,None],out=np.full_like(p[:,:2],-1),where=p[:,2,None]>0)
            u,v=np.floor(uv+.5).astype(int).T
            inside=(q[:,2]>0)&(u>=0)&(u<w)&(v>=0)&(v<h)
            ii=np.flatnonzero(inside)
            match=depths[j][v[ii],u[ii]]
            support[ii]+=abs(q[ii,2]-match)<=.025*np.maximum(q[ii,2],match)
        keep=support>0
        points.append(world[keep])
        original=rgb if source_rgb is None else original_rgb_grid(source_rgb[i],(h,w))
        colors.append(original[ok][keep])
    xyz,rgb=np.concatenate(points),np.concatenate(colors)
    if not len(xyz):
        raise RuntimeError("Dense estimates did not agree across RGB views")
    # Prefer a stable spatial budget rather than giving repeat pixels more weight.
    _,index=np.unique(np.floor(xyz/(mid*.003)).astype(np.int64),axis=0,return_index=True)
    index=index[np.linspace(0,len(index)-1,min(max_points,len(index)),dtype=int)]
    return xyz[index],rgb[index],list(map(int,map(len,points)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    root,out=a.fixture,a.output
    out.mkdir()
    names,poses,sparse,sparse_rgb,bounds=sfm(root,out)
    images=[]
    for n in names:
        with Image.open(root/"input_rgb"/n) as img:
            images.append(np.asarray(img.convert("RGB").resize((320,240),Image.Resampling.LANCZOS)))
    k=TUM_FR3_K.copy()
    k[:2]*=.5
    k[:2,2]-=.25
    dense,dense_rgb,accepted=dense_reconstruct(images,poses,k,bounds)
    np.savez_compressed(out/"reconstruction.npz",points=dense,colors=dense_rgb,
                        sparse_points=sparse,sparse_colors=sparse_rgb,image_names=names,
                        camera_to_world=poses)
    # Measured poses establish evaluation scale after inference, not camera geometry.
    indices=[int(Path(n).stem) for n in names]
    with np.load(root/"measured.npz",allow_pickle=False) as f:
        scale,rot,trans,res=fit_similarity(poses[:,:3,3],f["input_c2w"][indices,:3,3])
        truth,poses_hold=f["heldout_depth_m"],f["heldout_c2w"]
    valid=np.isfinite(truth)&(truth>0)
    scores={}
    for name,pts in (("sparse",sparse),("dense",dense)):
        metric=pts@rot.T*scale+trans
        scores[name]={}
        for radius in (0,1):
            z=np.stack([render_depth(metric,c,TUM_FR3_K,d.shape) for c,d in zip(poses_hold,truth)])
            if radius:
                from scipy.ndimage import minimum_filter
                z=minimum_filter(z,size=(1,3,3),mode="constant",cval=np.inf)
            use=valid&np.isfinite(z)
            err=abs(z[valid]-truth[valid])
            scores[name][str(radius)]=dict(points=len(metric),coverage=float(use.sum()/valid.sum()),
                                          inside_5cm=float((err<=.05).mean()),
                                          mae_m=float(abs(z[use]-truth[use]).mean()) if use.any() else None)
    result=dict(rgb_inputs=len(list((root/"input_rgb").glob("*.png"))),registered=len(names),
                heldout_views=len(truth),measured_pixels=int(valid.sum()),
                alignment_camera_center_median_m=float(np.median(res)),
                depth_bounds_in_reconstruction_units=list(bounds),accepted_by_view=accepted,scores=scores)
    (out/"report.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
