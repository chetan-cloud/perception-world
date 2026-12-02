"""CPU-only incremental merge replay using saved three-/four-photo geometry."""
import argparse
import json
from pathlib import Path

import numpy as np

from perception.reconstruction.benchmark import TUM_FR3_K, fit_similarity, input_correspondences, render_depth
from perception.reconstruction.incremental import conservative_merge
from perception.reconstruction.visibility import NEAR_METERS
from scripts.three_seed_ablation import score_transitions


def replay(root):
    root = Path(root)
    paths = {arm:root/arm/"reconstruction"/"geometry.npz" for arm in ("seed_only","gap","sweep")}
    params = ("input_depth_m","input_c2w","heldout_depth_m","heldout_c2w")
    with np.load(root/"gap/measured.npz", allow_pickle=False) as g, np.load(root/"sweep/measured.npz", allow_pickle=False) as s:
        if not all(np.array_equal(g[k][:3] if k.startswith("input") else g[k],
                                  s[k][:3] if k.startswith("input") else s[k], equal_nan=True) for k in params):
            raise ValueError("Expected the same measured seeds and holdouts")
        depths, poses, truth, hp = (g[k][:3] if k.startswith("input") else g[k] for k in params)
    for i in range(3):
        name = f"{i:02d}.png"
        if len({(root/arm/"input_rgb"/name).read_bytes() for arm in paths}) != 1:
            raise ValueError(f"Shared seed photos differ: {name}")
    if truth.ndim == 2:
        truth,hp = truth[None],hp[None]
    near = np.linalg.norm(hp[:,None,:3,3]-poses[None,:,:3,3],axis=-1).min(axis=1) <= NEAR_METERS

    def align(model):
        keys = ("depth","confidence","world_to_camera","intrinsics","image_bounds")
        x,y = input_correspondences({k:model[k][:3] for k in keys},depths,poses)
        return fit_similarity(x,y)[:3]

    def project(points, alignment):
        scale,rot,trans = alignment
        aligned = points @ rot.T * scale + trans
        return np.stack([render_depth(aligned,p,TUM_FR3_K,z.shape) for p,z in zip(hp,truth)])

    report = {}
    with np.load(paths["seed_only"], allow_pickle=False) as base:
        base_fit = align(base)
        seed_projection = project(base["points"],base_fit)
        for arm in ("gap","sweep"):
            with np.load(paths[arm], allow_pickle=False) as extended:
                merged, diagnostics = conservative_merge(base,extended)
                projects = {"seed_only": seed_projection, "gap": project(merged,base_fit),
                            "sweep": project(extended["points"],align(extended))}
            summary = score_transitions(projects,truth,near)
            for row in summary.values():
                m = row["models"]
                m["incremental"],m["full_rerun"] = m.pop("gap"),m.pop("sweep")
            report[arm] = dict(merge=diagnostics,scores=summary)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a = p.parse_args()
    print(json.dumps(replay(a.root),indent=2))
