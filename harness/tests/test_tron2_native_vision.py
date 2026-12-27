"""Image-only tests with arbitrary world origins, heights and optical poses."""

import json
from dataclasses import asdict

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rua_harness.benches.tron2.native_vision import annotate, detect, side_hint, unproject


def _scene(origin, yaw, *, disk=True, corner=False, obstacle=False):
    """Ray cast a raised disk, empty collar and warm panel above a grey background."""
    h, w = 300, 450
    k = np.array([[425.0, 0, 207.2], [0, 382.0, 144.7], [0, 0, 1.0]])
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xz", [147, yaw], degrees=True).as_matrix()
    pose[:3, 3] = origin
    v, u = np.indices((h, w))
    rays = np.stack((u, v, np.ones_like(u)), -1) @ np.linalg.inv(k).T @ pose[:3, :3].T
    d = -1.1 / rays[..., 2]
    rgb = np.full((h, w, 3), [148, 158, 166], dtype=np.uint8)

    def paint(distance, pixel, shape, color):
        depth = -distance / rays[..., 2]
        points = rays * depth[..., None]
        center = points[pixel[1], pixel[0]]
        delta = points - center
        visible = shape(delta[..., 0], delta[..., 1]) & (depth <= d)
        d[visible], rgb[visible] = depth[visible], color
        return center + origin

    panel = paint(
        0.94,
        (447, 150) if corner else (310, 150),
        lambda x, y: (abs(x) < (0.022 if corner else 0.16)) & (abs(y) < (0.026 if corner else 0.15)),
        [177, 146, 102],
    )
    if obstacle:
        paint(0.87, (310, 150), lambda x, y: np.hypot(x, y) < 0.042, [20, 80, 180])
    paint(0.84, (170, 160), lambda x, y: abs(np.hypot(x, y) - 0.033) < 0.006, [154, 155, 161])
    target = None
    if disk:
        target = paint(0.79, (109, 141), lambda x, y: np.hypot(x, y) <= 0.032, [70, 72, 74])
    return (rgb, d.astype(np.float32), k, pose), target, panel


@pytest.mark.parametrize("origin,yaw", [((-1.15, 2.3, 4.4), 0), ((4.2, -6, -1.5), 73)])
def test_arbitrary_camera_pose_and_height(origin, yaw):
    args, target, panel = _scene(origin, yaw)
    rgb, depth, k, pose = args
    (disk,) = detect(*args)
    np.testing.assert_allclose(disk.xyz, target, atol=0.0015)
    np.testing.assert_allclose(unproject(disk.pixel, depth[..., None], k, pose), target, atol=0.003)
    assert disk.radius_m == pytest.approx(0.032, abs=0.002)
    (table,) = detect(*args, kind="table")
    assert table.radius_m > 0.13
    np.testing.assert_allclose(table.xyz, panel, atol=0.015)
    original = rgb.copy()
    labeled = annotate(rgb, [disk, table])
    assert labeled.shape == rgb.shape and labeled.dtype == np.uint8
    assert not np.array_equal(labeled, rgb)
    np.testing.assert_array_equal(rgb, original)
    json.dumps([asdict(disk), asdict(table)], allow_nan=False)


def test_tiny_corner_guides_exploration_only_and_ring_is_not_a_disk():
    args, _, panel = _scene([0, 0, 0], 0, disk=False, corner=True)
    assert not detect(*args, kind="puck")
    assert not detect(*args, kind="table")
    hint = side_hint(*args)
    assert hint is not None and hint.radius_m < 0.060
    np.testing.assert_allclose(hint.xyz, panel, atol=0.03)


def test_visible_obstacle_shrinks_clearance_and_grey_shelf_is_excluded():
    args, _, _ = _scene([0, 0, 3], 0, obstacle=True)
    (table,) = detect(*args, kind="table")
    assert 0.060 <= table.radius_m < 0.125
    assert np.linalg.norm(np.subtract(table.pixel, (310, 150))) > 20
    args[0][:] = [180, 180, 185]
    assert detect(*args, kind="table") == []
    assert side_hint(*args) is None


def test_invalid_depth_is_not_a_point():
    (rgb, depth, k, pose), _, _ = _scene([0, 0, 0], 0)
    depth[:] = np.nan
    depth[0] = np.inf
    depth[1] = 0
    assert not detect(rgb, depth, k, pose)
    assert side_hint(rgb, depth, k, pose) is None
    with pytest.raises(ValueError, match="depth"):
        unproject((1, 0), depth, k, pose)
    with pytest.raises(ValueError, match="outside"):
        unproject((-1, 0), depth, k, pose)


def test_keep_camera_on_near_side_of_measured_plane():
    args, _, panel = _scene((0.8, -1.5, 1.1), 26)
    limit = panel[0] - 0.05
    (table,) = detect(*args, kind="table", halfspace=(1.0, 0.0, limit))
    assert table.xyz[0] <= limit
    assert 0.06 <= table.radius_m < 0.13
    assert not detect(*args, kind="table", halfspace=(1.0, 0.0, limit - 0.12))
