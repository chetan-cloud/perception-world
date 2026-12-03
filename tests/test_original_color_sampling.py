import numpy as np

from scripts.whole_rgb_baseline import local_contrast_details, original_rgb_grid


def test_rgb_samples_are_literal_source_camera_pixels():
    source=np.arange(9*14*3,dtype=np.uint8).reshape(9,14,3)
    actual=original_rgb_grid(source,(3,7))
    np.testing.assert_array_equal(actual,source[[1,4,7]][:,[1,3,5,7,9,11,13]])


def test_normalization_does_not_invent_detail_in_uniform_black():
    for value in (0.,.06,.5):
        assert np.max(np.abs(local_contrast_details(np.full((64,64),value,np.float32)))) < 1e-6
