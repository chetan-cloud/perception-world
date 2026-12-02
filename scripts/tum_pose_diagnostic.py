"""Inspect measured-depth reprojection error versus recorded camera motion."""
import argparse
import json

import numpy as np

from scripts.office_view_replay import measured_cloud, read_views
from perception.reconstruction.benchmark import TUM_FR3_K, compare_depth, depth_regions, render_depth, visibility_summary


def diagnose(path):
    offsets=(1.,1.10,1.25,1.5,2.,3.,5.,8.,12.)
    views=read_views(path,offsets=offsets)
    depth0,pose0,t0=views[offsets[0]]
    cloud=measured_cloud(depth0,pose0,stride=1)
    src_interior,_ = depth_regions(depth0)
    smooth_cloud=measured_cloud(np.where(src_interior,depth0,0),pose0,stride=1)
    results=[]
    for off in offsets:
        truth,pose,t=views[off]
        result=render_depth(cloud,pose,TUM_FR3_K,truth.shape)
        smooth=render_depth(smooth_cloud,pose,TUM_FR3_K,truth.shape)
        match=compare_depth(result,result,truth)["raw"]
        overlap=np.isfinite(result)&np.isfinite(truth)&(truth>0)
        delta=result[overlap]-truth[overlap]
        results.append(dict(offset_s=t-t0,translation_m=float(np.linalg.norm(pose[:3,3]-pose0[:3,3])),
            angle_deg=float(np.degrees(np.arccos(np.clip(pose[:3,2]@pose0[:3,2],-1,1)))),
            depth_mae_m=match["mae_m"],coverage=match["coverage"],
            target_regions=visibility_summary(result,truth),
            smooth_source_target_regions=visibility_summary(smooth,truth),
            front_more_than_5cm_pct=float(100*(delta<-.05).mean()) if len(delta) else None,
            behind_more_than_5cm_pct=float(100*(delta>.05).mean()) if len(delta) else None))
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mcap")
    a=p.parse_args()
    print(json.dumps(diagnose(a.mcap),indent=2))
