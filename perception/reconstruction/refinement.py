"""Conservative CPU-only cleanup of an existing reconstruction export."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np


def isolated_point_mask(points, *, neighbors=6, factor=4.5, max_removed=0.10):
    """Reject isolated points using kth-neighbor radii in model coordinates."""
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected nonempty finite [N, 3] coordinates")
    if not isinstance(neighbors, int) or neighbors < 1 or not np.isfinite(factor) or factor <= 1 or not 0 <= max_removed < 1:
        raise ValueError("Expected neighbors >= 1, factor > 1, and 0 <= max_removed < 1")
    keep = np.ones(len(points), dtype=bool)
    report = dict(neighbors=neighbors, radius_factor=factor, max_removed_fraction=max_removed,
                  median_radius=None, cutoff_radius=None, candidates=0, status="applied")
    if len(points) <= neighbors:
        return keep, dict(report, status="too_few_points")
    # k=1 includes the query point; request only the kth other distance.
    radii = cKDTree(points).query(points, k=[neighbors + 1])[0][:, 0]
    median = float(np.median(radii))
    if median <= 0 or not np.isfinite(radii).all():
        return keep, dict(report, status="degenerate_distances", median_radius=median)
    mad = float(np.median(np.abs(radii - median)))
    cutoff = max(factor * median, median + 6 * 1.4826 * mad)
    candidate = radii > cutoff
    report.update(median_radius=median, cutoff_radius=cutoff, candidates=int(candidate.sum()))
    if candidate.mean() > max_removed:
        return keep, dict(report, status="removal_budget_exceeded")
    return ~candidate, report


def refine_geometry(source, output, **settings):
    """Write a separate, immutable-by-default refined export and JSON report."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError("Choose a new output directory outside the raw reconstruction")
    asset = source / "geometry.npz"
    with np.load(asset, allow_pickle=False) as data:
        points, colors, source_view = (data[key] for key in ("points", "colors", "source_view"))
    if colors.shape != points.shape or colors.dtype != np.uint8 or source_view.shape != (len(points),):
        raise ValueError("Point, color, and source-view arrays must align")
    keep, report = isolated_point_mask(points, **settings)
    digest = hashlib.sha256()
    with asset.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    report.update(schema_version=1, method="robust_knn_isolation", input_points=len(points),
                  output_points=int(keep.sum()), removed_points=int((~keep).sum()),
                  raw_geometry_sha256=digest.hexdigest(),
                  units="unscaled_model_coordinates",
                  limitations=["No point movement or hole filling", "Geometry accuracy not validated",
                               "Dense floating clusters may survive"])
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".refine-", dir=output.parent))
    try:
        np.savez_compressed(stage / "refined.npz", points=points[keep], colors=colors[keep],
                            source_view=source_view[keep], retained_indices=np.flatnonzero(keep))
        with (stage / "refined.ply").open("w", encoding="ascii") as handle:
            handle.write(f"ply\nformat ascii 1.0\nelement vertex {keep.sum()}\nproperty float x\nproperty float y\n"
                         "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
            for xyz, rgb in zip(points[keep], colors[keep]):
                handle.write(" ".join([*(f"{v:.9g}" for v in xyz), *(str(int(v)) for v in rgb)]) + "\n")
        (stage / "refinement.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Raw reconstruction directory containing geometry.npz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--neighbors", type=int, default=6)
    parser.add_argument("--factor", type=float, default=4.5)
    parser.add_argument("--max-removed", type=float, default=0.10)
    args = parser.parse_args()
    print(json.dumps(refine_geometry(args.source, args.output, neighbors=args.neighbors,
                                     factor=args.factor, max_removed=args.max_removed), indent=2))


if __name__ == "__main__":
    main()
