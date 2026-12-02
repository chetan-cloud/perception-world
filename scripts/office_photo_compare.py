"""Compare photo-only reconstructions sharing the same seeds and held-out depth."""
import argparse
import json
from pathlib import Path

import numpy as np

from perception.capture import Scene
from perception.reconstruction.visibility import score_visibility
from perception.reconstruction.benchmark import (
    TUM_FR3_K, compare_depth, fit_similarity, input_correspondences, render_depth,
)


def compare(root, *, evaluate_only=False):
    root = Path(root)
    arms = ("gap", "sweep")
    frames = {a: json.loads((root/a/"frames.json").read_text())["frames"] for a in arms}
    if (any(len(f) < 5 for f in frames.values()) or frames["gap"][:3] != frames["sweep"][:3]
            or frames["gap"][4:] != frames["sweep"][4:]
            or frames["gap"][3] == frames["sweep"][3]):
        raise ValueError("Expected the same three seeds, different additions, and an identical held-out frame")
    for a in arms:
        if len({x["rgb_index"] for x in frames[a]}) != len(frames[a]):
            raise ValueError("Inputs and held-out frames must be distinct")
    projections, alignment, runtimes = {}, {}, {}
    truth = None
    seed_depths, seed_poses = None, None
    for a in arms:
        arm = root/a
        raw = arm/"reconstruction"
        if not evaluate_only:
            scene = Scene.prepare(arm/"input_rgb", arm/"prepared", preset="small", max_frames=4)
            scene.reconstruct(raw, max_views=4, max_points=100_000)
        runtimes[a] = json.loads((raw/"reconstruction.json").read_text()).get("runtime", {})
        with np.load(raw/"geometry.npz", allow_pickle=False) as g, np.load(arm/"measured.npz", allow_pickle=False) as m:
            seed = {k: g[k][:3] for k in ("depth", "confidence", "world_to_camera", "intrinsics", "image_bounds")}
            if g["depth"].shape[0] != 4:
                raise ValueError(f"Expected exactly four reconstructed views for {a}")
            input_depths, input_poses = m["input_depth_m"][:3], m["input_c2w"][:3]
            if seed_depths is None:
                seed_depths, seed_poses = input_depths, input_poses
            elif (not np.array_equal(seed_depths, input_depths, equal_nan=True)
                  or not np.array_equal(seed_poses, input_poses)):
                raise ValueError("Measured seed maps and poses must match across the arms")
            x, y = input_correspondences(seed, input_depths, input_poses)
            scale, R, t, residual = fit_similarity(x, y)
            alignment[a] = dict(scale=scale, seed_median_residual_m=float(np.median(residual)))
            z, evaluation_pose = m["heldout_depth_m"], m["heldout_c2w"]
            if z.ndim == 2:
                z, evaluation_pose = z[None], evaluation_pose[None]
            if z.ndim != 3 or not len(z) or evaluation_pose.shape != (len(z), 4, 4):
                raise ValueError("Expected one or more held-out depth maps and matching camera poses")
            if len(z) != len(frames[a]) - 4:
                raise ValueError("Held-out maps and frame manifest do not match")
            if truth is None:
                truth, heldout_pose = z.copy(), evaluation_pose.copy()
            elif not np.array_equal(truth, z, equal_nan=True) or not np.array_equal(heldout_pose, evaluation_pose):
                raise ValueError("Held-out sensor maps and poses must match across the arms")
            cloud = g["points"]@R.T*scale+t
            projections[a] = np.stack([render_depth(cloud, pose, TUM_FR3_K, d.shape)
                                       for d, pose in zip(z, evaluation_pose)])
    metrics = compare_depth(projections["gap"], projections["sweep"], truth)
    visibility = score_visibility(seed_depths, seed_poses, truth, heldout_pose, projections)
    return dict(gap=metrics["raw"], sweep=metrics["filtered"], shared_pixels=metrics["shared_pixels"],
                measured_pixels=metrics["measured_pixels"], heldout_views=len(truth), alignment=alignment,
                runtime=runtimes, frames=frames, visibility=visibility)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--evaluate-only", action="store_true", help="Score existing per-arm reconstructions without GPU")
    args = p.parse_args()
    output = json.dumps(compare(args.root, evaluate_only=args.evaluate_only), indent=2)
    print(output)
