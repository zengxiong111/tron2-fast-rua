"""Synthetic camera offsets must not change the selected disk's location."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tron2_sim.cabinet")

from rua_harness.benches.tron2.cabinet import locate, rack_view
from rua_harness.benches.tron2.camera_options import camera_selection


def test_location_and_crop_follow_calibration(monkeypatch):
    import os

    monkeypatch.setenv("TRON2_CAMERA_BUNDLE", "original")
    with camera_selection("nominal"):
        assert os.environ["TRON2_CAMERA_BUNDLE"] == "nominal"
    assert os.environ["TRON2_CAMERA_BUNDLE"] == "original"
    for cx in (260.0, 311.0):
        cam = SimpleNamespace(
            rgb=np.zeros((480, 640, 3), np.uint8),
            depth_m=np.ones((480, 640)),
            K=np.array([[400.0, 0, cx], [0, 400.0, 240], [0, 0, 1]]),
            T_world_camera=np.eye(4),
        )
        cam.to_pixel = lambda p, center=cx: (center - p[1] * 400, 240)
        cam.T_world_camera[:3, :3] = np.diag([1.0, -1.0, -1.0])
        cam.T_world_camera[:3, 3] = [0.63, 0.14, -0.005]
        v, u = np.indices(cam.depth_m.shape)
        cam.depth_m[(v - 240) ** 2 + (u - cx) ** 2 <= 25**2] = 0.5
        assert rack_view(cam).shape == (122, 502, 3)
        assert locate(cam, 1) == pytest.approx([0.63, 0.14, -0.505])
        with pytest.raises(ValueError):
            locate(cam, 2)
        # A rail hides the back half. The visible points' bounding box is biased.
        cam.depth_m[u > cx] = 1.0
        assert locate(cam, 1)[0] < 0.62
        assert locate(cam, 1, radius=25 * 0.5 / 400) == pytest.approx([0.63, 0.14, -0.505])
