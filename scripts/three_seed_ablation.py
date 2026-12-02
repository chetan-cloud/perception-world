"""Compare saved four-photo arms with an actual matched three-photo run."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from perception.capture import Scene
from perception.reconstruction.benchmark import TUM_FR3_K, fit_similarity, input_correspondences, render_depth
from perception.reconstruction.visibility import NEAR_METERS, TOLERANCE_METERS

ARMS = ("seed_only", "gap", "sweep")


def score_transitions(projections, truth, near):
    truth, near = np.asarray(truth), np.asarray(near, bool)
    if (truth.ndim != 3 or near.shape != (len(truth),) or set(projections) != set(ARMS)
            or any(np.shape(z) != truth.shape for z in projections.values())):
        raise ValueError("Expected matching three-arm depth stacks and near/far flags")
    valid = np.isfinite(truth) & (truth > 0)
    correct = {}
    for arm, z in projections.items():
        z = np.asarray(z)
        correct[arm] = valid & np.isfinite(z) & (z > 0) & (np.abs(z-truth) <= TOLERANCE_METERS)
    report = {}
    for stratum, which in (("all", np.ones(len(truth), bool)), ("near", near), ("far", ~near)):
        n = int(valid[which].sum())
        ref = correct["seed_only"][which]
        models = {}
        for arm in ARMS:
            good = correct[arm][which]
            models[arm] = dict(accurate_pct=float(100*good.sum()/n) if n else None,
                               gained=int((good & ~ref).sum()), lost=int((ref & ~good).sum()))
        report[stratum] = dict(measured=n, models=models)
    return report


def evaluate(root, *, evaluate_only=False):
    root = Path(root)
    meta = [json.loads((root/a/"frames.json").read_text())["frames"] for a in ARMS[1:]]
    if (min(map(len, meta)) < 5 or meta[0][:3] != meta[1][:3]
            or meta[0][4:] != meta[1][4:] or meta[0][3] == meta[1][3]
            or any(len({m["rgb_index"] for m in arm}) != len(arm) for arm in meta)):
        raise ValueError("Expected matched seeds, distinct additions, and matched held-outs")
    for i in range(3):
        name = f"{i:02d}.png"
        if (root/"gap"/"input_rgb"/name).read_bytes() != (root/"sweep"/"input_rgb"/name).read_bytes():
            raise ValueError(f"RGB seed differs across arms: {name}")
    measurements = []
    for arm in ARMS[1:]:
        with np.load(root/arm/"measured.npz", allow_pickle=False) as m:
            measurements.append((m["input_depth_m"][:3], m["input_c2w"][:3],
                                 m["heldout_depth_m"], m["heldout_c2w"]))
    if not all(np.array_equal(x, y, equal_nan=True) for x, y in zip(*measurements)):
        raise ValueError("Sensor seed or test data differs across arms")
    depths, poses, truth, hp = measurements[0]
    if truth.ndim == 2:
        truth, hp = truth[None], hp[None]
    if len(truth) != len(meta[0])-4 or hp.shape != (len(truth),4,4):
        raise ValueError("Held-out sensor arrays do not match the frame manifest")
    baseline = root/"seed_only"
    if not evaluate_only:
        rgb = baseline/"input_rgb"
        rgb.mkdir(parents=True)
        for i in range(3):
            name = f"{i:02d}.png"
            shutil.copyfile(root/"gap"/"input_rgb"/name, rgb/name)
        scene = Scene.prepare(rgb, baseline/"prepared", preset="small", max_frames=3)
        scene.reconstruct(baseline/"reconstruction", max_views=3, max_points=100000)
    rgb = baseline/"input_rgb"
    if {p.name for p in rgb.iterdir()} != {f"{i:02d}.png" for i in range(3)}:
        raise ValueError("Baseline must contain exactly three seed images")
    for photo in rgb.iterdir():
        if photo.read_bytes() != (root/"gap"/"input_rgb"/photo.name).read_bytes():
            raise ValueError(f"Baseline photo differs from the shared seed: {photo.name}")
    projections, alignment = {}, {}
    for arm in ARMS:
        with np.load(root/arm/"reconstruction"/"geometry.npz", allow_pickle=False) as g:
            if len(g["depth"]) != (3 if arm == "seed_only" else 4):
                raise ValueError(f"Wrong reconstructed view count for {arm}")
            keys = ("depth", "confidence", "world_to_camera", "intrinsics", "image_bounds")
            x, y = input_correspondences({k:g[k][:3] for k in keys}, depths, poses)
            scale, rot, trans, e = fit_similarity(x, y)
            aligned = g["points"] @ rot.T * scale + trans
            projections[arm] = np.stack([render_depth(aligned, p, TUM_FR3_K, d.shape)
                                         for p, d in zip(hp, truth)])
            alignment[arm] = float(np.median(e))
    near = np.linalg.norm(hp[:, None, :3, 3] - poses[None, :, :3, 3], axis=-1).min(axis=1) <= NEAR_METERS
    return dict(alignment_seed_median_m=alignment, scores=score_transitions(projections, truth, near))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root, evaluate_only=args.evaluate_only), indent=2))
