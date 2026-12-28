"""Checks for household lever detection, door motion and complete room entry."""

import base64

import numpy as np
import pytest

pytest.importorskip("tron2_sim.oem_mobile")

from rua_harness.benches.tron2 import native_door as door
from rua_harness.benches.tron2.native_door_audit import crossing

PLAN = dict(door_color="teal", handle_color="yellow", robot_actions=["grip handle", "pull door open", "enter room"])


def test_single_sentence_and_unmodified_sensors():
    images = [b"head", b"left", b"right"]
    body = door.query("fake", images)
    (user,) = body["messages"]
    task, *views = user["content"]
    assert user["role"] == "user" and task == {
        "type": "text",
        "text": "Open the door by its handle and go into the next room.",
    }
    assert [base64.b64decode(v["image_url"]["url"].split(",")[1]) for v in views] == images
    assert all(word not in body["grammar"] for word in ("grasp", "push", "pull", "teal", "yellow"))
    assert door.parse_plan(PLAN) == "pull"
    assert (
        door.parse_plan(dict(PLAN, robot_actions=["grasp the handle", "push door open", "go through the door"]))
        == "push"
    )


@pytest.mark.parametrize(
    "change",
    [
        dict(handle_color="silver"),
        dict(door_color="black"),
        dict(robot_actions=["pull", "grasp the handle"]),
        dict(robot_actions=["grip handle", "pull door open", "stop"]),
        dict(robot_actions=["grip handle", "turn handle", "enter room"]),
        dict(hinge=[0.4, 0.2]),
    ],
)
def test_unsupported_request(change):
    with pytest.raises(ValueError):
        door.parse_plan(PLAN | change)


def image(bars, camera_y=0):
    """Calibrated synthetic sensor with a planar door and horizontal pulls."""
    k = np.array([[430, 0, 320], [0, 430, 240], [0, 0, 1.0]])
    t = np.array([[0, 0, 1, -0.7], [-1, 0, 0, camera_y], [0, -1, 0, 1.0], [0, 0, 0, 1.0]])
    v, u = np.indices((480, 640))
    slopes = (320 - u) / 430
    depth = np.full(v.shape, 0.925)
    rgb = np.zeros((*v.shape, 3), np.uint8)
    rgb[abs(camera_y + depth * slopes) < 0.49] = [24, 100, 125]
    for z in bars:
        mask = (abs(camera_y + slopes * 0.819 + 0.335) < 0.073) & (abs(1 + (240 - v) * 0.819 / 430 - z) < 0.014)
        depth[mask] = 0.819
        rgb[mask] = [195, 150, 30]
    return rgb, depth, k, t


def test_horizontal_handle_requires_wrist_depth_and_unique_bar():
    frames = dict(head=image([1]), right_wrist=image([1], -0.1))
    target = door.locate(frames)
    assert np.allclose(target["center"], [0.134, -0.335, 1.0], atol=0.003)
    assert np.allclose(target["pivot"], [0.269, 0.489], atol=0.004)
    assert abs(door.aperture(frames["head"], target)) < 0.2
    with pytest.raises(ValueError, match="one horizontal"):
        door.locate(dict(frames, head=image([1.0, 1.17])))
    with pytest.raises(ValueError, match="wrist"):
        door.locate(dict(frames, right_wrist=image([])))


def test_swing_about_estimated_pivot_and_release_before_braking():
    row = dict(mobile=dict(chassis_pose=[-0.66, -0.06, 0, 1, 0, 0, 0]))
    cmd = door.push(row, [0.269, 0.489])
    assert np.allclose([cmd["vx"] - 0.549 * cmd["wz"], cmd["vy"] + 0.929 * cmd["wz"]], 0)
    assert cmd["wz"] > 0 and 0 < cmd["release_ms"] < cmd["n"] * 40
    assert door.velocity(row, [1.2, 0])["n"] <= 100
    with pytest.raises(ValueError):
        door.push(row, [0.25, -1.0])


def test_no_partial_entry_or_clipping():
    def boxes(x, width=0.33):
        return np.array([[x - 0.5, -width, 0.0]]), np.array([[x + 0.51, width, 1.8]])

    approach = boxes(-0.6)
    through = boxes(0.25)
    assert crossing([approach, through, boxes(1.3)])["full_crossing"]
    assert not crossing([approach, through, boxes(0.71)])["full_crossing"]
    assert not crossing([approach, boxes(0.25, 0.55), boxes(1.3)])["full_crossing"]
    assert not crossing([approach, boxes(1.3)])["full_crossing"]


def test_grip_gate():
    row = dict(net_jaw_contacts_n=[0, 0, 17, 16], openings=[1, 0.33])
    assert door.loaded(row)
    for n in [0, float("nan"), float("inf")]:
        assert not door.loaded(dict(row, net_jaw_contacts_n=[0, 0, 16, n]))
    assert not door.loaded(dict(row, openings=[1, 0]))


def test_wall_slab_interpolates_crossing_triangles():
    from rua_harness.benches.tron2.native_door_audit import FAR, NEAR, clip_slab

    verts = np.array([[0.0, -0.61, 1.0], [0.4, -0.32, 1.0], [0.4, -0.32, 0.8]])
    xyz = clip_slab(verts, np.array([[0, 1, 2]]))
    assert np.isclose(xyz[:, 0].min(), NEAR)
    assert np.isclose(xyz[:, 0].max(), FAR)
    assert xyz[:, 1].min() > -0.5


def test_staged_pose_does_not_clear_a_closed_door():
    from rua_harness.benches.tron2.native_door_audit import crossing

    lo = np.array([[-0.9, -0.33, 0.1], [-0.02, -0.22, 1.0]])
    hi = np.array([[-0.32, 0.33, 1.7], [0.12, 0.22, 1.1]])
    assert not crossing([(lo, hi)])["full_crossing"]


def test_pose_feedback_limits_drive_duration():
    for yaw in (-0.4, 0, 0.4):
        pose = [-0.5, -0.30, 0, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        row = {"mobile": {"chassis_pose": pose}}
        cmd = door.velocity(row, [-0.65, 0.0])
        assert 1 <= cmd["n"] <= 100
        assert max(abs(cmd[k]) for k in ("vx", "vy", "wz")) <= 0.276
        assert abs(cmd["n"] * 0.04 * cmd["wz"] + yaw) < 1e-6
