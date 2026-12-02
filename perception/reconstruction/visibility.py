"""Shared measured-seed visibility reference for held-out reconstruction scores."""
import numpy as np

from .benchmark import TUM_FR3_K, camera_points, render_depth, visibility_summary

# Freeze protocol before inspecting scene errors. Translation alone is not
# visibility: the overlap reference separately captures viewpoint/occlusion.
NEAR_METERS = .30
TOLERANCE_METERS = .05


def measured_seed_cloud(depths, poses, intrinsics=TUM_FR3_K):
    depths, poses = np.asarray(depths), np.asarray(poses)
    if depths.ndim != 3 or not len(depths) or poses.shape != (len(depths), 4, 4):
        raise ValueError("Expected measured seed depths and matching camera poses")
    if not np.isfinite(poses).all():
        raise ValueError("Expected finite seed poses")
    clouds = []
    for depth, pose in zip(depths, poses):
        y, x = np.where(np.isfinite(depth) & (depth > 0))
        xyz = camera_points(x, y, depth[y, x], intrinsics)
        clouds.append(xyz @ pose[:3, :3].T + pose[:3, 3])
    return np.concatenate(clouds)


def visibility_classes(reference, measured, tolerance=TOLERANCE_METERS):
    reference, measured = np.asarray(reference), np.asarray(measured)
    if reference.shape != measured.shape or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Expected matching depth maps and finite positive tolerance")
    valid = np.isfinite(measured) & (measured > 0)
    overlap = valid & np.isfinite(reference) & (reference > 0)
    delta = np.zeros_like(measured, dtype=float)
    delta[overlap] = reference[overlap] - measured[overlap]
    return {
        "seed_agrees": overlap & (np.abs(delta) <= tolerance),
        "seed_in_front": overlap & (delta < -tolerance),
        "seed_behind": overlap & (delta > tolerance),
        "seed_unprojected": valid & ~overlap,
    }


def _model_stats(depth, truth, mask):
    projected = mask & np.isfinite(depth) & (depth > 0)
    delta = depth[projected] - truth[projected]
    n = int(mask.sum())
    return {
        "measured": n,
        "projected": len(delta),
        "within_5cm": int((np.abs(delta) <= TOLERANCE_METERS).sum()),
        "in_front": int((delta < -TOLERANCE_METERS).sum()),
        "behind": int((delta > TOLERANCE_METERS).sum()),
        "mae_m": float(np.abs(delta).mean()) if len(delta) else None,
    }


def score_visibility(seed_depths, seed_poses, heldout_depths, heldout_poses, models,
                     *, intrinsics=TUM_FR3_K):
    """Reference uses identical seed data for every arm; it never masks main scores."""
    seed_poses = np.asarray(seed_poses)
    truth, poses = np.asarray(heldout_depths), np.asarray(heldout_poses)
    if truth.ndim != 3 or not len(truth) or poses.shape != (len(truth), 4, 4):
        raise ValueError("Expected held-out depth images and matching poses")
    if not np.isfinite(poses).all() or any(np.shape(x) != truth.shape for x in models.values()):
        raise ValueError("Invalid held-out poses or model projections")
    cloud = measured_seed_cloud(seed_depths, seed_poses, intrinsics)
    summary = dict(near_max_translation_m=NEAR_METERS, tolerance_m=TOLERANCE_METERS,
                   strata={"near": [], "far": []}, by_view=[])
    for i, (depth, pose) in enumerate(zip(truth, poses)):
        nearest = float(np.linalg.norm(seed_poses[:, :3, 3] - pose[:3, 3], axis=1).min())
        stratum = "near" if nearest <= NEAR_METERS else "far"
        reference = render_depth(cloud, pose, intrinsics, depth.shape)
        masks = visibility_classes(reference, depth)
        summary["strata"][stratum].append(i)
        summary["by_view"].append(dict(
            heldout_index=i, stratum=stratum, nearest_seed_translation_m=nearest,
            measured_reference=visibility_summary(reference, depth, tolerance_m=TOLERANCE_METERS),
            model_by_reference_class={
                arm: {key: _model_stats(stack[i], depth, mask) for key, mask in masks.items()}
                for arm, stack in models.items()
            },
        ))
    return summary


def score_measured_samples(paths):
    """Run the shared-seed control from one or two saved TUM sensor packages."""
    from .benchmark import compare_depth

    reference_inputs, measured_arms = None, {}
    for i, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as package:
            inputs, input_poses, truth, poses = (
                package[key] for key in ("input_depth_m", "input_c2w",
                                         "heldout_depth_m", "heldout_c2w")
            )
        if truth.ndim == 2:
            truth, poses = truth[None], poses[None]
        shared = (inputs[:3], input_poses[:3], truth, poses)
        if reference_inputs is None:
            reference_inputs = shared
        elif not all(np.array_equal(x, y, equal_nan=True) for x, y in zip(reference_inputs, shared)):
            raise ValueError("Measured seeds and held-out data must match across arms")
        cloud = measured_seed_cloud(inputs, input_poses)
        measured_arms[f"arm_{i}"] = np.stack([
            render_depth(cloud, pose, TUM_FR3_K, depth.shape) for depth, pose in zip(truth, poses)
        ])
    if not 1 <= len(measured_arms) <= 2:
        raise ValueError("Provide one or two measured packages")
    report = score_visibility(*reference_inputs, measured_arms)
    if len(measured_arms) == 2:
        report["measured_arm_comparison"] = compare_depth(*measured_arms.values(), truth)
    return report


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measured", nargs="+", help="One or two measured.npz packages, in arm order")
    args = parser.parse_args()
    print(json.dumps(score_measured_samples(args.measured), indent=2))
