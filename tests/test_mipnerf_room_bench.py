import struct

import numpy as np

from scripts.mipnerf_room_bench import INPUTS, SEED_HASHES, TEST, accuracy, calibrated_pinhole, shape_k


def test_room_photo_budget_and_holdout_split():
    assert len(INPUTS) == 5
    assert set(SEED_HASHES) <= set(INPUTS)
    assert set(TEST).isdisjoint(INPUTS)


def test_room_camera_downscale_preserves_pixel_center(tmp_path):
    camera = tmp_path / "cameras.bin"
    camera.write_bytes(struct.pack("<QiiQQdddd", 1, 1, 1, 800, 600, 700., 700., 400., 300.))
    width,height,k = calibrated_pinhole(camera)
    assert (width,height) == (800,600)
    np.testing.assert_allclose(shape_k(k,.5,.5), [[350,0,199.5],[0,350,149.5],[0,0,1]])


def test_sparse_depth_consistency_ignores_unmeasured_pixels():
    valid, agree = accuracy(np.array([1.01, 2.06, 3., np.inf]),
                            np.array([1.,   2.,   np.inf, 4.]))
    np.testing.assert_array_equal(valid, [True, True, False, True])
    np.testing.assert_array_equal(agree, [True, False, False, False])
