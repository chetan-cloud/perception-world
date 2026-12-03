"""Triangulate proposed missing-region features using two or more real input photos."""
import argparse
import itertools
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

from scripts.check_generated_room_view import gray,pairs
from scripts.mipnerf_cabinet_surface import reproject,triangulate


def matched_tracks(candidate, gap, originals):
    sift=cv2.SIFT_create(nfeatures=3000,contrastThreshold=.012)
    margin=np.uint8(uniform_filter(gap.astype(float),size=5)>.65)*255
    k0,d0=sift.detectAndCompute(gray(candidate),margin)
    tracks={}
    if d0 is None or len(d0)<2:return tracks
    bf=cv2.BFMatcher()
    for view,photo in enumerate(originals):
        kp,ds=sift.detectAndCompute(gray(photo),None)
        if ds is None or len(ds)<2:continue
        back={m.queryIdx:m.trainIdx for m,n in bf.knnMatch(ds,d0,k=2) if m.distance<.78*n.distance}
        for m,n in bf.knnMatch(d0,ds,k=2):
            if m.distance<.78*n.distance and back.get(m.trainIdx)==m.queryIdx:
                tr=tracks.setdefault(m.queryIdx,dict(uv=k0[m.queryIdx].pt,references={}))
                tr["references"][view]=kp[m.trainIdx].pt
    return tracks


def grounded(track,poses,k,target):
    observations=track["references"]
    winner=None
    for a,b in itertools.combinations(observations,2):
        pt=triangulate(np.array([observations[a],observations[b]]),poses[[a,b]],k)
        rays=pt-poses[[a,b],:3,3]
        ray=rays/np.linalg.norm(rays,axis=1,keepdims=True)
        angle=np.degrees(np.arccos(np.clip(ray[0]@ray[1],-1.,1.)))
        if angle<1.5:continue
        inliers=[]; e=[]
        for j,xy in observations.items():
            pred,z=reproject(pt[None],poses[j],k)
            delta=np.linalg.norm(pred[0]-xy)
            if z[0]>0 and delta<=1.8:
                inliers.append(j);e.append(float(delta))
        if len(inliers)<2:continue
        uv,depth=reproject(pt[None],target,k)
        td=float(np.linalg.norm(uv[0]-track["uv"]))
        if depth[0]<=0 or td>2.5:continue
        candidate=((len(inliers),-td,-float(np.mean(e))),pt,inliers,td)
        if winner is None or candidate[0]>winner[0]:winner=candidate
    return winner


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for z in ("baseline","metadata","proposal","out"):p.add_argument(z,type=Path)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    with np.load(args.baseline/"geometry.npz") as f: poses,k,names=(f[z] for z in ("poses","intrinsics","image_names"))
    with np.load(args.metadata) as f: target,gap,known=(f[z] for z in ("target_pose","mask","known_rgb"))
    photos=[np.array(Image.open(args.baseline/"input_rgb"/n).convert("RGB")) for n in names]
    h,w=gap.shape
    gen=np.array(Image.open(args.proposal).convert("RGB").resize((w,h),Image.Resampling.LANCZOS))
    x,y=pairs(gen,known,region_b=~gap)
    fit=None
    if len(x)>=3:
        fit,inlier=cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=3.,
                                              maxIters=3000,confidence=.995)
    n=int(inlier.sum()) if fit is not None else 0
    spatial=np.ptp(y[inlier.ravel().astype(bool)],axis=0)/[w,h] if n>=2 else np.zeros(2)
    # A failed global pose lock prevents us from treating its geometry as an aligned camera view.
    registration=(n>=18 and np.min(spatial)>=.30)
    affine=fit if fit is not None else np.array([[1.,0.,0.],[0.,1.,0.]])
    aligned=cv2.warpAffine(gen,affine,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    preview=np.where(gap[:,:,None],aligned,known)
    Image.fromarray(preview).save(args.out/"inferred-appearance-only.png")
    tracks=matched_tracks(aligned,gap,photos) if registration else {}
    coords=[];colors=[];support=[];errors=[]
    for tr in tracks.values():
        m=grounded(tr,poses,k,target)
        if m is None:continue
        _,point,inliers,error=m
        j=min(inliers,key=lambda v:np.linalg.norm(poses[v,:3,3]-target[:3,3]))
        u,v=np.rint(tr["references"][j]).astype(int)
        coords.append(point);colors.append(photos[j][v,u]);support.append(len(inliers));errors.append(error)
    np.savez_compressed(args.out/"real_supported_points.npz",points=np.asarray(coords).reshape(-1,3),
                        colors=np.asarray(colors,np.uint8).reshape(-1,3),real_views=support)
    results=dict(anchor_matches=len(x),anchor_inliers=n,anchor_spread=spatial.tolist(),
                 passed_camera_registration=bool(registration),detected_gap_tracks=len(tracks),
                 with_two_real_views=sum(len(t["references"])>=2 for t in tracks.values()),
                 triangulated_point_proposals=len(coords),
                 max_target_reprojection_px=max(errors) if errors else None,
                 incorporated_triangles=0,
                 note="Candidate points only; real views supply their depth and color. No synthetic-only point promotion.")
    (args.out/"grounding-report.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results,indent=2))


if __name__=="__main__":main()
