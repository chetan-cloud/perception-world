"""Offline RGB-D replay of equal-budget camera selection, using recorded poses."""
import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
from scipy.spatial.transform import Rotation

from perception.reconstruction.benchmark import TUM_FR3_K, camera_points, render_depth
from perception.reconstruction.next_view import diversity_multiplier, pose_scores
from perception.reconstruction.visibility import NEAR_METERS, TOLERANCE_METERS

SEED = (1., 3., 5.)
CANDIDATES = (2., 4., 6., 7., 8., 9., 10., 11., 12., 13.)
HOLDOUT = (5.5, 8.5, 11.5, 13.5)
BUDGET = 3


def read_views(path, start_offset=0, *, offsets=None):
    wanted = (*SEED, *CANDIDATES, *HOLDOUT) if offsets is None else tuple(offsets)
    depths = {}
    poses, start = [], None
    with open(path, "rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for _, ch, _, msg in reader.iter_decoded_messages(topics=["/depth", "/ground-truth"]):
            t = msg.timestamp.seconds + msg.timestamp.nanos * 1e-9
            if start is not None and t > start + start_offset + max(wanted) + .15:
                break
            if ch.topic == "/depth":
                if start is None:
                    start = t
                key = min(wanted, key=lambda s:abs(t-start-start_offset-s))
                delta = abs(t-start-start_offset-key)
                if delta < .10 and (key not in depths or delta < depths[key][0]):
                    depths[key] = (delta, t, bytes(msg.data))
            else:
                p, q = msg.pose.position, msg.pose.orientation
                pose = np.eye(4)
                pose[:3,:3] = Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix()
                pose[:3,3] = [p.x,p.y,p.z]
                poses.append((t,pose))
    if set(depths) != set(wanted) or not poses:
        raise ValueError("Missing predetermined samples or motion-capture poses")
    views={}
    for key,(_,t,img) in depths.items():
        tp,pose=min(poses,key=lambda x:abs(x[0]-t))
        if abs(tp-t) > .020:
            raise ValueError(f"Pose is too far from depth timestamp at offset {key}")
        d=np.asarray(Image.open(io.BytesIO(img)), np.float32)/5000
        views[key]=(d,pose,t)
    if len({x[2] for x in views.values()}) != len(wanted):
        raise ValueError("Frame overlap between splits")
    return views


def measured_cloud(depth, pose, stride=3):
    y,x=np.mgrid[:depth.shape[0]:stride,:depth.shape[1]:stride]
    z=depth[y,x]
    valid=np.isfinite(z)&(z>0)
    xyz=camera_points(x[valid],y[valid],z[valid],TUM_FR3_K)
    return xyz@pose[:3,:3].T+pose[:3,3]


def fuse(clouds, voxel=.012):
    xyz=np.concatenate(clouds)
    _,ind=np.unique(np.floor(xyz/voxel).astype(np.int64),axis=0,return_index=True)
    return xyz[np.sort(ind)]


def replay(views):
    assert set(SEED).isdisjoint(CANDIDATES) and set(SEED+CANDIDATES).isdisjoint(HOLDOUT)
    seed_clouds=[measured_cloud(*views[s][:2]) for s in SEED]
    seed=fuse(seed_clouds)
    shape=views[SEED[0]][0].shape
    def choose(diverse):
        pool=list(CANDIDATES)
        chosen,log=[],[]
        for _ in range(BUDGET):
            pose=views[chosen[-1] if chosen else SEED[-1]][1]
            scores=pose_scores(fuse(seed_clouds+[measured_cloud(*views[s][:2]) for s in chosen]),
                               np.stack([views[s][1] for s in pool]),pose,TUM_FR3_K,shape)
            adjusted = scores[:,0].copy()
            if diverse:
                extra = np.array([views[s][1] for s in chosen])
                adjusted = np.where(adjusted >= 0, adjusted*diversity_multiplier(
                    np.stack([views[s][1] for s in pool]), extra), adjusted)
            winner=int(np.argmax(adjusted))
            if scores[winner,0] < 0:
                # Equal-budget fallback: choose the nearest remaining timestamp.
                winner=min(range(len(pool)),key=lambda j:abs(pool[j]-(chosen[-1] if chosen else SEED[-1])))
            log.append(dict(selected=pool[winner],score=float(scores[winner,0]), adjusted_score=float(adjusted[winner]),
                            frontier_tiles=int(scores[winner,1]),observed_tile_fraction=float(scores[winner,2])))
            chosen.append(pool.pop(winner))
        return chosen,log
    chosen,log = choose(False)
    varied,varied_log = choose(True)
    traces={}
    selected={"gap_guided":chosen,"diverse_gap":varied,"fixed_sweep":[CANDIDATES[i] for i in [0, (len(CANDIDATES)-1)//2, len(CANDIDATES)-1]]}
    for i in range(16):
        selected[f"random_{i:02d}"]=np.random.default_rng(i).choice(CANDIDATES,BUDGET,replace=False).tolist()
    selected["seed_only"]=[]
    depth_total, common_denom=0,0
    stratum_totals = {"near": 0, "far": 0}
    heldout_strata = {}
    seed_positions = np.stack([views[s][1][:3, 3] for s in SEED])
    for h in HOLDOUT:
        truth, c2w, _=views[h]
        valid=np.isfinite(truth)&(truth>0)
        n = int(valid.sum())
        depth_total += n
        distance = float(np.linalg.norm(seed_positions - c2w[:3, 3], axis=1).min())
        stratum = "near" if distance <= NEAR_METERS else "far"
        stratum_totals[stratum] += n
        heldout_strata[h] = dict(stratum=stratum, nearest_seed_translation_m=distance, measured_pixels=n)
        render={"seed_only":render_depth(seed,c2w,TUM_FR3_K,truth.shape)}
        for k,ids in selected.items():
            if ids:
                xyz=fuse(seed_clouds+[measured_cloud(*views[s][:2]) for s in ids])
                render[k]=render_depth(xyz,c2w,TUM_FR3_K,truth.shape)
        common=valid & np.logical_and.reduce([np.isfinite(d) for d in render.values()])
        common_denom+=int(common.sum())
        for name,d in render.items():
            mask=valid&np.isfinite(d)
            a=traces.setdefault(name,dict(pixels=0,l1=0.,common_l1=0., near=0, far=0))
            a[stratum] += int((np.abs(d[mask] - truth[mask]) <= TOLERANCE_METERS).sum())
            a["pixels"]+=int(mask.sum())
            a["l1"]+=float(np.abs(d[mask]-truth[mask]).sum())
            a["common_l1"]+=float(np.abs(d[common]-truth[common]).sum())
    if not depth_total or not common_denom:
        raise ValueError("No measured depth or shared projection coverage in held-out views")
    for k,a in traces.items():
        by_stratum = {s: a.pop(s) for s in stratum_totals}
        a.update(accurate_coverage_5cm=sum(by_stratum.values()) / depth_total,
                 accurate_coverage_5cm_by_stratum={s: by_stratum[s] / n if n else None
                                                   for s, n in stratum_totals.items()},
                 coverage=a["pixels"]/depth_total,
                 mae_m=a.pop("l1")/max(a["pixels"],1),
                 paired_mae_m=a.pop("common_l1")/max(common_denom,1),
                 selected_offsets=selected[k])
    random=[v for k,v in traces.items() if k.startswith("random_")]
    return dict(protocol="Measured-depth replay with known poses; not VGGT or physical capture.",
                budget=BUDGET,seed_offsets=SEED,candidate_offsets=CANDIDATES,heldout_offsets=HOLDOUT,
                depth_pixels=depth_total,common_pixels=common_denom,
                heldout_strata=heldout_strata, measured_pixels_by_stratum=stratum_totals,
                accurate_tolerance_m=TOLERANCE_METERS, near_max_translation_m=NEAR_METERS,
                capture_timestamps={s:views[s][2] for s in sorted(views)},
                gap_log=log,diverse_gap_log=varied_log,methods=traces,
                random_mean={k:float(np.mean([r[k] for r in random]))
                             for k in ("coverage","mae_m","paired_mae_m","accurate_coverage_5cm")},
                random_mean_accurate_coverage_5cm_by_stratum={
                    s: float(np.mean([r["accurate_coverage_5cm_by_stratum"][s] for r in random])) if n else None
                    for s, n in stratum_totals.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("office_mcap")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--start-offset",type=float,default=0.)
    a=p.parse_args()
    if not np.isfinite(a.start_offset) or a.start_offset < 0:
        p.error("--start-offset must be nonnegative")
    result=replay(read_views(a.office_mcap,a.start_offset))
    result["window_start_offset_s"] = a.start_offset
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    for key in ("seed_only","gap_guided","diverse_gap","fixed_sweep"):
        print(key,result["methods"][key])
    print("16-seed random mean",result["random_mean"])
