"""Probe RGB-only pose recovery with optical flow and a relative-depth prior."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from perception.reconstruction.benchmark import TUM_FR3_K,camera_points,fit_similarity

def track(a,b):
    solver=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    forward=solver.calc(a,b,None); reverse=solver.calc(b,a,None)
    h,w=a.shape
    y,x=np.mgrid[7:h-7:6,7:w-7:6];x=x.ravel();y=y.ravel()
    app=np.stack([x,y],axis=-1).astype(np.float32)
    end=app+forward[y,x]
    tx,ty=end.T
    within=(tx>4)&(tx<w-4)&(ty>4)&(ty<h-4)
    uv=np.round(end).astype(int).clip([0,0],[w-1,h-1])
    bounce=forward[y,x]+reverse[uv[:,1],uv[:,0]]
    edges=cv2.cornerMinEigenVal(a,blockSize=6)[y,x]
    mask=within&(np.linalg.norm(bounce,axis=1)<.9)&(edges>np.quantile(edges,.40))
    return app[mask],end[mask]


def pose_candidates(a,b,inv,k):
    xy,uv=track(a,b)
    if len(xy)<55:return None
    xx,yy=np.rint(xy).astype(int).T
    m=inv[yy,xx]
    low,high=np.quantile(m,[.10,.90]); scale=high-low
    if scale<1e-5:return None
    v=np.clip((m-low)/scale,-.15,1.50)
    options=[]
    for offset in [.35,.65,1.0]:
        xyz=camera_points(xy[:,0],xy[:,1],1/(offset+v),k)
        test=((xx//12)+3*(yy//12))%5==0
        ok,rot,t,ids=cv2.solvePnPRansac(np.ascontiguousarray(xyz[~test]),
             np.ascontiguousarray(uv[~test]),k,None,iterationsCount=700,
             reprojectionError=1.75,confidence=.997,flags=cv2.SOLVEPNP_EPNP)
        if not ok or len(ids)<40 or not test.any():continue
        pred=cv2.projectPoints(xyz[test],rot,t,k,None)[0].reshape(-1,2)
        err=np.linalg.norm(pred-uv[test],axis=1)
        # Robust relative pose must explain separated in-image validation tracks.
        good=err<=1.75
        if good.sum()<15 or good.mean()<.25:continue
        spread=np.ptp(uv[test][good],axis=0)/[a.shape[1],a.shape[0]]
        if min(spread)<.18:continue
        r=cv2.Rodrigues(rot)[0]
        t=t.ravel()
        pose=np.eye(4);pose[:3,:3]=r.T;pose[:3,3]=-r.T@t
        report=dict(input_tracks=len(xy),fit_inliers=len(ids),heldout_inliers=int(good.sum()),
                    heldout_tracks=int(len(err)),relative_offset=offset,
                    median_validation_px=float(np.median(err)))
        options.append(((good.sum(),-np.median(err)),pose,report))
    return max(options,key=lambda a:a[0]) if options else None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for z in ("fixture","relative","out"):p.add_argument(z,type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2);cv2.setRNGSeed(16)
    files=sorted((a.fixture/"input_rgb").glob("*.png"))
    photos=[np.array(Image.open(f).convert("L")) for f in files]
    with np.load(a.relative) as f:inverse=f["depths"]
    k=TUM_FR3_K
    tries=[]
    for anchor,im in enumerate(photos):
        batch={anchor:np.eye(4)}
        checks={}
        for j,other in enumerate(photos):
            if anchor==j:continue
            match=pose_candidates(im,other,inverse[anchor],k)
            if match is None:continue
            _,batch[j],checks[str(j)]=match
        tries.append((len(batch),sum(r["heldout_inliers"] for r in checks.values()),anchor,batch,checks))
    quality,n,anchor,table,checks=max(tries,key=lambda x:x[:2])
    names=np.asarray([files[j].name for j in sorted(table)])
    poses=np.stack([table[j] for j in sorted(table)])
    np.savez_compressed(a.out/"poses.npz",poses=poses,image_names=names)
    # Measured input pose verification only, after these candidates were persisted.
    data=dict(registered=quality,total=len(photos),anchor=anchor,flow_feature_checks=checks)
    if quality>=4:
        with np.load(a.fixture/"measured.npz") as f:
            real=f["input_c2w"][[int(Path(n).stem) for n in names]]
        try:
            _,rot,_,err=fit_similarity(poses[:,:3,3],real[:,:3,3])
            ang=np.rad2deg(np.arccos(np.clip((np.trace((rot@poses[:,:3,:3])@real[:,:3,:3].transpose(0,2,1),
                                                      axis1=1,axis2=2)-1)*.5,-1,1)))
            data.update(metric_center_median_m=float(np.median(err)),max_center_m=float(np.max(err)),
                        median_rotation_deg=float(np.median(ang)),
                        status="passed" if np.median(err)<.025 and np.median(ang)<4. else "failed_pose_verification")
        except ValueError as e:data.update(status="failed_pose_verification",error=str(e))
    else:data["status"]="unregistered_views"
    (a.out/"report.json").write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(data,indent=2))

if __name__=="__main__":main()
