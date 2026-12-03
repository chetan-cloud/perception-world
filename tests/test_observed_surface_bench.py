import numpy as np

from scripts.observed_surface_bench import local_surface, score


def test_fills_inside_plane_not_outside_footprint():
    depth = np.full((21, 24), np.inf)
    yy, xx = np.indices(depth.shape)
    plane = 1. / (.51 + .0001 * xx + .0002 * yy)
    depth[3:18, 4:20] = plane[3:18, 4:20]
    depth[8:12, 10:14] = np.inf
    uv, val = local_surface(depth)
    assert len(val) >= 8
    assert np.all((uv[:, 0] >= 10) & (uv[:, 0] < 14))
    assert np.all((uv[:, 1] >= 8) & (uv[:, 1] < 12))
    np.testing.assert_allclose(val, plane[uv[:,1], uv[:,0]])


def test_refuses_depth_step_and_large_gap():
    depth = np.full((20, 21), np.inf)
    depth[:, :8] = 1.
    depth[:, 10:] = 1.5
    assert not local_surface(depth)[0].size
    depth[:, 8:20] = np.inf
    depth[:, -1] = 1.
    assert not local_surface(depth, max_edge_px=10)[0].size


def test_score_distinguishes_new_correct_from_displaced_correct():
    result = score(np.array([np.inf, 1., np.inf, 2.]),
                   np.array([1.02, .91, 1.07, 2.]), np.array([1., 1., 1., 0.]))
    assert result["new_pixels"] == 2
    assert result["new_within_5cm"] == 1
    assert result["prior_correct_lost"] == 1
    assert result["completed_within_5cm"] == result["raw_within_5cm"]
