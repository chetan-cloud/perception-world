import numpy as np

from scripts.mipnerf_dark_seed import dark_regions, seed_plane


def test_dark_regions_use_photo_luminance_and_preserve_separation():
    photo = np.full((60, 80, 3), 170, dtype=np.uint8)
    photo[9:46, 3:30] = 15
    photo[12:44, 51:70] = 19
    dark, labels, _ = dark_regions(photo)
    assert dark[18, 12] and dark[15, 60] and not dark[20, 40]
    assert labels[18, 12] != labels[15, 60]


def test_seed_plane_fills_inside_supported_bounds_only():
    a, b = np.meshgrid(np.arange(5, 70, 5), np.arange(5, 55, 5))
    uv = np.c_[a.ravel(), b.ravel()]
    depth = 1 / (.52 + .002 * uv[:, 0] + .001 * uv[:, 1])
    propose = seed_plane(uv, depth, np.random.default_rng(6))
    targets = np.array([[32, 28], [90, 40]])
    inside, inv = propose(targets)
    np.testing.assert_array_equal(inside, [True, False])
    np.testing.assert_allclose(inv[0], .52 + .002 * 32 + .001 * 28)
