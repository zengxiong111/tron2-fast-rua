"""Unmarked ray-cast RGB-D fixtures independent of the cabinet simulator."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rua_harness.benches.tron2.native_vision import unproject
from rua_harness.benches.tron2.native_visual import find_metal_top


def _frame(occupied, *, offset=0.0, clip=-1, color=(23, 23, 24)):
    """Five raised collars, a shelf and zero or more reflective round tops."""
    k = np.array([[456.0, 0, 201.0], [0, 468.0, 136.0], [0, 0, 1.0]])
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xz", [164, 35], degrees=True).as_matrix()
    pose[:3, 3] = [-2.3 + offset, 4.1, 2.8]
    v, u = np.indices((280, 430))
    rays = np.stack((u, v, np.ones_like(u)), -1) @ np.linalg.inv(k).T @ pose[:3, :3].T
    depth = -0.82 / rays[..., 2]
    rgb = np.full((*depth.shape, 3), [162, 165, 167], dtype=np.uint8)
    centers = []
    for index in range(5):
        center = np.array([-2.14 + (index - 2) * 0.114, 3.91, 2.02])
        centers.append(center)
        for height in (1.99, 2.02):
            d = (height - pose[2, 3]) / rays[..., 2]
            x, y, _ = (pose[:3, 3] + d[..., None] * rays - center).transpose(2, 0, 1)
            radius = np.hypot(x, y)
            if height < center[2]:
                mask = (radius < 0.046) & (radius > 0.029)
                rgb[mask] = [177, 175, 166]
            elif index in occupied:
                mask = radius < 0.033
                rgb[mask] = color
                rgb[mask & (abs(x + y) < 0.005)] = 254
                hidden = mask & (x < clip * 0.033)
                rgb[hidden] = 0
                depth[hidden] = 0
                mask &= ~hidden
            else:
                continue
            depth[mask] = d[mask]
    return (rgb, depth, k, pose), centers


@pytest.mark.parametrize("index", range(5))
def test_finds_occupied_collar_without_fixed_pixel_or_camera(index):
    head, centers = _frame({index})
    wrist, _ = _frame({index}, offset=0.055, clip=-0.7)
    frames = {"head": head, "left_wrist": wrist}
    result = find_metal_top(frames)
    assert result is not None and 0 < result.confidence <= 1
    np.testing.assert_allclose(result.world, centers[index], atol=0.002)
    np.testing.assert_allclose(unproject(result.pixel, *frames[result.camera][1:]), centers[index], atol=0.003)


def test_prefers_unobstructed_view_and_rejects_missing_center():
    hidden, _ = _frame({3}, clip=0.4)
    clear, _ = _frame({3}, offset=0.03)
    assert find_metal_top({"head": hidden}) is None
    assert find_metal_top({"head": hidden, "right_wrist": clear}).camera == "right_wrist"


def test_independent_of_world_origin_yaw_and_shelf_height():
    (rgb, depth, k, pose), centers = _frame({1})
    change = np.eye(4)
    change[:3, :3] = Rotation.from_euler("z", -79, degrees=True).as_matrix()
    change[:3, 3] = [5.2, -4.1, -3.6]
    result = find_metal_top({"left_wrist": (rgb, depth, k, change @ pose)})
    np.testing.assert_allclose(result.world, (change @ np.r_[centers[1], 1])[:3], atol=0.002)
    assert find_metal_top({"left_wrist": (rgb, np.full_like(depth, np.nan), k, pose)}) is None


def test_abstains_on_empty_collars_colored_distractor_and_equally_plausible_parts():
    for frame, _ in (_frame(set()), _frame({2}, color=(12, 48, 170)), _frame({1, 3})):
        assert find_metal_top({"head": frame}) is None
