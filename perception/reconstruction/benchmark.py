"""Held-out RGB-D geometry evaluation with an input-only similarity alignment."""
import argparse
import json
from pathlib import Path

import numpy as np

TUM_FR3_K = np.array([[535.4, 0., 320.1], [0., 539.2, 247.6], [0., 0., 1.]])


def fit_similarity(source, target, *, iterations=4, trim=.80):
    """Fit y = scale * R @ x + t, not using any evaluation camera or depth."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    if (source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3
            or len(source) < 4 or not np.isfinite(source).all() or not np.isfinite(target).all()):
        raise ValueError("Expected at least four finite aligned 3D correspondences")
    if not 0 < trim <= 1 or iterations < 1:
        raise ValueError("Invalid fit controls")
    active = np.arange(len(source))
    for iteration in range(iterations):
        x, y = source[active], target[active]
        xc, yc = x-x.mean(0), y-y.mean(0)
        if np.linalg.matrix_rank(xc) < 2 or np.linalg.matrix_rank(yc) < 2:
            raise ValueError("Correspondences do not span a surface")
        u, singular, vt = np.linalg.svd(yc.T@xc / len(x))
        signs = np.ones(3)
        signs[-1] = np.linalg.det(u@vt)
        R = (u*signs) @ vt
        s = float((singular@signs) / np.square(xc).sum() * len(x))
        if s <= 0:
            raise ValueError("Alignment scale is not positive")
        t = y.mean(0) - s*(R @ x.mean(0))
        residual = np.linalg.norm(source @ R.T * s + t - target, axis=1)
        if iteration+1 < iterations:
            n = max(4, int(trim*len(source)))
            active = np.argsort(residual, kind="stable")[:n]
    return s, R, t, residual


def camera_points(x, y, z, K):
    xy = np.stack([x, y, np.ones_like(x)], axis=-1)
    return (xy @ np.linalg.inv(K).T) * z[:, None]


def input_correspondences(model, depths, poses, K=TUM_FR3_K, *, limit_per_view=8000):
    """Pair VGGT unprojections with registered input-depth unprojections."""
    predicted, confidence = model["depth"], model["confidence"]
    cams, model_K, bounds = (model[k] for k in ("world_to_camera","intrinsics","image_bounds"))
    if len(depths) != len(predicted) or len(poses) != len(depths):
        raise ValueError("One measured input depth and pose is required per model input")
    sources, targets = [], []
    rng = np.random.default_rng(9)
    for i, (measured, pose) in enumerate(zip(depths, poses)):
        h,w = measured.shape
        x1,y1,x2,y2,_,_ = bounds[i]
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid model image bounds")
        yy,xx = np.indices(predicted[i].shape)
        u = (xx-x1+.5) * w/(x2-x1)-.5
        v = (yy-y1+.5) * h/(y2-y1)-.5
        uvx = np.rint(u).astype(int).clip(0,w-1)
        uvy = np.rint(v).astype(int).clip(0,h-1)
        z = measured[uvy, uvx]
        p = predicted[i]
        valid = ((xx>=x1)&(xx<x2)&(yy>=y1)&(yy<y2)&(z>0)&np.isfinite(z)
                 &(p>0)&np.isfinite(p)&np.isfinite(confidence[i]))
        if not valid.any():
            raise ValueError(f"No valid input correspondences for view {i}")
        valid &= confidence[i] >= np.percentile(confidence[i][valid], 30)
        ids = np.flatnonzero(valid)
        if len(ids)>limit_per_view:
            ids = rng.choice(ids, limit_per_view, replace=False)
        yi,xi = np.unravel_index(ids,p.shape)
        pred_cam = camera_points(xi,yi,p[yi,xi],model_K[i])
        pred_world = (pred_cam-cams[i,:,3]) @ cams[i,:,:3]
        meas_cam = camera_points(uvx[yi,xi],uvy[yi,xi],z[yi,xi],K)
        meas_world = meas_cam @ pose[:3,:3].T + pose[:3,3]
        sources.append(pred_world)
        targets.append(meas_world)
    return np.concatenate(sources), np.concatenate(targets)


def render_depth(points, camera_to_world, intrinsics, shape):
    """Depth-buffer point samples at the held-out camera using optical-axis Z."""
    h,w = shape
    q = (points-camera_to_world[:3,3]) @ camera_to_world[:3,:3]
    q = q[np.isfinite(q).all(axis=1) & (q[:,2]>1e-6)]
    p = q @ intrinsics.T
    uv = p[:,:2]/p[:,2,None]
    valid = (uv[:,0]>=-.5)&(uv[:,0]<w-.5)&(uv[:,1]>=-.5)&(uv[:,1]<h-.5)
    u,v = np.floor(uv[valid]+.5).astype(int).T
    flat = np.full(h*w,np.inf)
    np.minimum.at(flat, v*w+u,q[valid,2])
    return flat.reshape(h,w)


def compare_depth(raw, filtered, measured):
    if raw.shape != filtered.shape or raw.shape != measured.shape:
        raise ValueError("Depth maps must have identical shapes")
    valid = np.isfinite(measured) & (measured>0)
    if not valid.any():
        raise ValueError("No measured evaluation pixels")
    masks = [valid & np.isfinite(d) & (d>0) for d in (raw,filtered)]
    paired = masks[0] & masks[1]

    def errors(depth, mask):
        delta = np.abs(depth[mask]-measured[mask])
        return dict(pixels=int(delta.size), mae_m=float(delta.mean()) if delta.size else None,
                    median_m=float(np.median(delta)) if delta.size else None)
    def accuracy_coverage(d):
        errors = np.abs(d[valid] - measured[valid])
        projected = np.isfinite(d[valid]) & (d[valid] > 0)
        return {f"within_{n}cm":float((projected & (errors <= n/100)).mean()) for n in (2,5,10)}

    return dict(measured_pixels=int(valid.sum()), shared_pixels=int(paired.sum()),
                raw={**errors(raw,masks[0]), "coverage":float(masks[0].sum()/valid.sum()),
                     "paired":errors(raw,paired), "accurate_coverage":accuracy_coverage(raw)},
                filtered={**errors(filtered,masks[1]), "coverage":float(masks[1].sum()/valid.sum()),
                          "paired":errors(filtered,paired), "accurate_coverage":accuracy_coverage(filtered)})


def evaluate(geometry, refined, sample):
    # fit first from input-only keys; read held-out depth and pose after the fit
    with np.load(geometry,allow_pickle=False) as model, np.load(sample,allow_pickle=False) as sensor:
        source,target = input_correspondences(model,sensor["input_depth_m"],sensor["input_c2w"])
        s,R,t,residual = fit_similarity(source,target)
        shape = sensor["heldout_depth_m"].shape
        def recast(cloud):
            return render_depth(cloud@R.T*s+t,sensor["heldout_c2w"],TUM_FR3_K,shape)
        with np.load(refined,allow_pickle=False) as filtered:
            keep=filtered["retained_indices"]
            if not np.array_equal(filtered["points"],model["points"][keep]):
                raise ValueError("Filtered points are not the claimed subset of the raw cloud")
            result = compare_depth(recast(model["points"]),recast(filtered["points"]),sensor["heldout_depth_m"])
    result["alignment"] = dict(input_correspondences=len(source), scale=s, rotation=R.tolist(),
                               translation=t.tolist(), input_median_residual_m=float(np.median(residual)))
    return result



def depth_regions(measured, *, abs_step_m=.025, relative_step=.01):
    """Separate locally smooth valid pixels from depth edges and missing-data boundaries."""
    measured=np.asarray(measured,float)
    if measured.ndim!=2 or min(measured.shape)<3:
        raise ValueError("Expected a 2D depth map at least 3x3")
    if abs_step_m < 0 or relative_step < 0:
        raise ValueError("Depth thresholds must be nonnegative")
    valid=np.isfinite(measured)&(measured>0)
    neighborhoods=np.lib.stride_tricks.sliding_window_view(measured,(3,3))
    ok=np.isfinite(neighborhoods)&(neighborhoods>0)
    spread=np.where(ok,neighborhoods,-np.inf).max(axis=(-2,-1)) - np.where(ok,neighborhoods,np.inf).min(axis=(-2,-1))
    threshold=np.maximum(abs_step_m, relative_step*measured[1:-1,1:-1])
    interior=np.zeros_like(valid)
    interior[1:-1,1:-1]=ok.all(axis=(-2,-1)) & (spread<=threshold)
    return interior, valid & ~interior


def visibility_summary(projected, measured, *, tolerance_m=.05):
    """Report signed residuals by target region, retaining undecidable samples in the counts."""
    projected, measured = np.asarray(projected,float), np.asarray(measured,float)
    if projected.shape!=measured.shape or tolerance_m<=0:
        raise ValueError("Expected matching depth images and a positive tolerance")
    interior, boundary=depth_regions(measured)
    active=np.isfinite(projected)&(projected>0)
    report={}
    for label,region in (("all",interior|boundary),("interior",interior),("edge_or_missing_neighbor",boundary)):
        matched=region & active
        z=projected[matched]-measured[matched]
        count=int(region.sum())
        report[label]=dict(measured=count, projected=int(matched.sum()),
            within_tolerance=int((np.abs(z)<=tolerance_m).sum()),
            in_front=int((z< -tolerance_m).sum()),
            behind=int((z> tolerance_m).sum()),
            mae_m=float(np.abs(z).mean()) if len(z) else None,
            bias_m=float(z.mean()) if len(z) else None,
            coverage=float(matched.sum()/count) if count else None)
    return report

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("geometry"); p.add_argument("refined"); p.add_argument("sample")
    args=p.parse_args()
    print(json.dumps(evaluate(args.geometry,args.refined,args.sample),indent=2))
