"""CPU candidate pose ranking; never reads candidate RGB or depth."""
import numpy as np

from perception.reconstruction.benchmark import render_depth


def pose_scores(points, candidate_c2w, current_c2w, intrinsics, shape, *, tile=24):
    """Prefer poses that expose gaps next to known geometry with modest motion."""
    points = np.asarray(points)
    poses = np.asarray(candidate_c2w)
    if poses.ndim != 3 or poses.shape[1:] != (4,4) or len(poses) == 0:
        raise ValueError("Expected one or more 4x4 camera-to-world poses")
    h,w = shape
    if h <= 0 or w <= 0 or tile < 2:
        raise ValueError("Invalid image size or tile")
    scores = []
    for pose in poses:
        valid = np.isfinite(render_depth(points,pose,intrinsics,shape))
        gh,gw = (h+tile-1)//tile,(w+tile-1)//tile
        padded = np.pad(valid,((0,gh*tile-h),(0,gw*tile-w)))
        count = padded.reshape(gh,tile,gw,tile).sum(axis=(1,3))
        known = count >= 2
        neighbors = np.zeros_like(known)
        neighbors[1:] |= known[:-1]; neighbors[:-1] |= known[1:]
        neighbors[:,1:] |= known[:,:-1]; neighbors[:,:-1] |= known[:,1:]
        frontiers = int((~known & neighbors).sum())
        overlap = float(known.mean())
        distance = float(np.linalg.norm(pose[:3,3]-current_c2w[:3,3]))
        # No evidence of scene overlap: don't prefer a look into empty space.
        score = float(frontiers * min(overlap/.25, 1.0)/(1.0+distance)) if overlap >= .08 else -1.0
        scores.append((score,frontiers,overlap,distance))
    return np.asarray(scores)


def diversity_multiplier(candidates, selected, *, distance_m=.25, angle_deg=15.):
    """Softly discount a candidate similar to any already selected pose.

    The translation scale is metric, so only use this with metric camera poses.
    A different viewing direction or enough translation can supply new evidence.
    """
    candidates, selected = np.asarray(candidates), np.asarray(selected)
    if distance_m <= 0 or not 0 < angle_deg <= 180:
        raise ValueError("Expected positive diversity scales")
    if candidates.ndim != 3 or candidates.shape[1:] != (4,4):
        raise ValueError("Expected candidate poses with shape (N,4,4)")
    if selected.size == 0:
        return np.ones(len(candidates))
    if selected.ndim != 3 or selected.shape[1:] != (4,4):
        raise ValueError("Expected selected poses with shape (N,4,4)")
    center = np.linalg.norm(candidates[:,None,:3,3]-selected[None,:,:3,3], axis=2)
    cos = np.clip(candidates[:,:3,2] @ selected[:,:3,2].T,-1,1)
    angle = np.degrees(np.arccos(cos))
    separation = np.hypot(center/distance_m, angle/angle_deg).min(axis=1)
    return .15+.85*np.minimum(separation,1.)
