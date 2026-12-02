"""Diagnose cross-view depth agreement without modifying a reconstruction."""
import argparse
import json
from pathlib import Path

import numpy as np

UNKNOWN, SUPPORT, OCCLUDED, CONTRADICTS, AMBIGUOUS = range(5)
LABELS = ("unknown", "support", "occluded", "contradicts", "ambiguous")


def assess(points, source_view, depth, confidence, cameras, intrinsics, bounds,
           *, relative_tolerance=.05, confidence_percentile=30):
    """Return per-point/view votes against other cameras' camera-z depth maps."""
    points, source_view, depth, confidence, cameras, intrinsics, bounds = map(
        np.asarray, (points, source_view, depth, confidence, cameras, intrinsics, bounds))
    if depth.ndim != 3 or min(depth.shape[1:]) < 3:
        raise ValueError("Expected depth [views, height >= 3, width >= 3]")
    v, h, w = depth.shape
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.isfinite(points).all() or source_view.shape != (len(points),)
            or source_view.dtype.kind not in "iu" or not ((source_view >= 0) & (source_view < v)).all()
            or confidence.shape != depth.shape or cameras.shape != (v, 3, 4)
            or intrinsics.shape != (v, 3, 3) or bounds.shape != (v, 6)
            or not all(np.isfinite(a).all() for a in (cameras, intrinsics, bounds))):
        raise ValueError("Invalid cloud, source IDs, projection metadata, or map shapes")
    if not 0 < relative_tolerance < 1 or not 0 <= confidence_percentile < 100:
        raise ValueError("Invalid relative tolerance or confidence percentile")
    votes = np.zeros((len(points), v), dtype=np.uint8)
    dy, dx = np.mgrid[-1:2, -1:2].reshape(2, -1)
    ymap, xmap = np.ogrid[:h, :w]
    for i in range(v):
        x1, y1, x2, y2 = bounds[i, :4]
        valid_map = (np.isfinite(depth[i]) & (depth[i] > 0) & np.isfinite(confidence[i])
                     & (xmap >= x1) & (xmap < x2) & (ymap >= y1) & (ymap < y2))
        if not valid_map.any():
            continue
        cutoff = np.percentile(confidence[i][valid_map], confidence_percentile)
        valid_map &= confidence[i] >= cutoff
        q = points @ cameras[i, :, :3].T + cameras[i, :, 3]
        projected = q @ intrinsics[i].T
        ids = np.flatnonzero((source_view != i) & (q[:, 2] > 0) & (projected[:, 2] > 0)
                            & np.isfinite(projected).all(axis=1))
        uv = projected[ids, :2] / projected[ids, 2, None]
        inside = ((uv[:, 0] >= max(1, x1)) & (uv[:, 0] < min(w - 1, x2))
                  & (uv[:, 1] >= max(1, y1)) & (uv[:, 1] < min(h - 1, y2)))
        ids, uv = ids[inside], uv[inside]
        xx = np.rint(uv[:, 0]).astype(int)[:, None] + dx
        yy = np.rint(uv[:, 1]).astype(int)[:, None] + dy
        inside_grid = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        xp, yp = xx.clip(0, w - 1), yy.clip(0, h - 1)
        reliable = inside_grid & valid_map[yp, xp]
        z = depth[i][yp, xp]
        query = q[ids, 2, None]
        tol = relative_tolerance * np.maximum(z, query)
        near = (np.abs(query - z) <= tol) & reliable
        behind = (query - z > tol) & reliable
        ahead = (z - query > tol) & reliable
        count = reliable.sum(axis=1)
        enough = count >= 5
        votes[ids[enough], i] = AMBIGUOUS
        # Demand agreement from all reliable neighbors for either signed verdict.
        # A depth edge should not vote against a point based on one background pixel.
        for condition, label in ((behind, OCCLUDED), (ahead, CONTRADICTS)):
            votes[ids[enough & (condition.sum(axis=1) == count)], i] = label
        votes[ids[enough & (near.sum(axis=1) >= np.ceil(.8 * count))], i] = SUPPORT
    candidate = ((votes == CONTRADICTS).sum(axis=1) >= 2) & ~(votes == SUPPORT).any(axis=1)
    return votes, candidate


def run(input_path, output, *, relative_tolerance=.05):
    input_path, output = Path(input_path).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(input_path.parent):
        raise ValueError("Choose a new output directory outside the raw reconstruction")
    with np.load(input_path, allow_pickle=False) as raw:
        points, source, depth, confidence, cameras, intrinsics, bounds = (raw[k] for k in
            ("points", "source_view", "depth", "confidence", "world_to_camera", "intrinsics", "image_bounds"))
    votes, candidates = assess(points, source, depth, confidence, cameras, intrinsics, bounds,
                               relative_tolerance=relative_tolerance)
    eligible = source[:, None] != np.arange(depth.shape[0])
    report = dict(point_count=len(points), views=int(depth.shape[0]), relative_tolerance=relative_tolerance,
                  candidates=int(candidates.sum()), candidate_indices_file="cross_view.npz",
                  counts={name: int(((votes == n) & eligible).sum()) for n, name in enumerate(LABELS)},
                  note="Model predictions share inputs; this is an internal consistency diagnostic, not ground truth.")
    output.mkdir(parents=True)
    np.savez_compressed(output / "cross_view.npz", votes=votes, source_view=source,
                        candidate_indices=np.flatnonzero(candidates))
    (output / "cross_view.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry")
    parser.add_argument("--output", required=True)
    parser.add_argument("--relative-tolerance", type=float, default=.05)
    args = parser.parse_args()
    print(json.dumps(run(args.geometry, args.output, relative_tolerance=args.relative_tolerance)))


if __name__ == "__main__":
    main()
