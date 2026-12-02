import json

import numpy as np
import pytest

from perception.reconstruction.refinement import isolated_point_mask, refine_geometry


def sample():
    x, y = np.meshgrid(np.arange(24), np.arange(24))
    plane = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)] * .02
    # A thin, supported structure; a global smoothing pass could erase it.
    leg = np.c_[np.full(20, .24), np.full(20, .24), np.arange(1, 21) * .02]
    outliers = np.array([[2., 2., 2.], [-2., 1., 3.]])
    return np.vstack([plane, leg, outliers])


def test_keeps_thin_structure_and_removes_isolated_points_at_any_scale():
    pts = sample()
    keep, report = isolated_point_mask(pts)
    assert report["status"] == "applied"
    assert keep[:-2].all() and not keep[-2:].any()
    np.testing.assert_array_equal(keep, isolated_point_mask(pts * 300 + 17)[0])


def test_removal_budget_fails_closed():
    keep, result = isolated_point_mask(sample(), max_removed=0)
    assert keep.all() and result["candidates"] == 2
    assert result["status"] == "removal_budget_exceeded"


def test_small_and_degenerate_clouds_are_left_alone():
    assert isolated_point_mask(np.ones((3, 3)))[1]["status"] == "too_few_points"
    assert isolated_point_mask(np.ones((20, 3)))[1]["status"] == "degenerate_distances"
    with pytest.raises(ValueError, match="finite"):
        isolated_point_mask([[np.nan, 0, 0]])


def test_refine_export_preserves_raw_and_aligned_arrays(tmp_path):
    source, output = tmp_path / "raw", tmp_path / "clean"
    source.mkdir()
    pts = sample()
    colors = np.arange(pts.size, dtype=np.uint8).reshape(pts.shape)
    views = np.arange(len(pts)) % 3
    raw = source / "geometry.npz"
    np.savez_compressed(raw, points=pts, colors=colors, source_view=views)
    before = raw.read_bytes()
    report = refine_geometry(source, output)
    assert raw.read_bytes() == before
    assert report["removed_points"] == 2
    assert json.loads((output / "refinement.json").read_text()) == report
    with np.load(output / "refined.npz") as data:
        np.testing.assert_array_equal(data["points"], pts[:-2])
        np.testing.assert_array_equal(data["colors"], colors[:-2])
        np.testing.assert_array_equal(data["source_view"], views[:-2])
        np.testing.assert_array_equal(data["retained_indices"], np.arange(len(pts)-2))
    assert f"element vertex {len(pts)-2}" in (output / "refined.ply").read_text()
    with pytest.raises(ValueError, match="new output"):
        refine_geometry(source, output)
    with pytest.raises(ValueError, match="outside"):
        refine_geometry(source, source / "nested")
