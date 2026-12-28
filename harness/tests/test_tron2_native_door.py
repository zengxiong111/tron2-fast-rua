"""Checks for household lever detection, door motion and complete room entry."""

import numpy as np
import pytest

pytest.importorskip("tron2_sim.oem_mobile")

from rua_harness.benches.tron2 import native_door as door
from rua_harness.benches.tron2.native_door_audit import crossing


def test_press_tracks_rotating_handle():
    class Hand:
        def pad_center(self, arm):
            assert arm == "right"
            return np.array([0.59, -0.28, -0.26])

        def plan_pad(self, arm, center, angle):
            return center, angle

    hand = Hand()
    center, angles = door.depress(hand)
    shaft = hand.pad_center("right") - [0, 0.067, 0]
    assert np.isclose(np.linalg.norm(center - shaft), 0.067)
    assert center[2] < -0.28 and angles == [0, 0, -113]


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
    cmd = door.swing_drive(row, [0.269, 0.489], "push")
    assert np.allclose([cmd["vx"] - 0.549 * cmd["wz"], cmd["vy"] + 0.929 * cmd["wz"]], 0)
    assert cmd["wz"] > 0 and 0 < cmd["release_ms"] < cmd["n"] * 40
    reverse = door.swing_drive(row, [0.269, 0.489], "pull")
    assert reverse["vx"] < 0 and reverse["wz"] < 0 and "release_ms" not in reverse
    assert door.velocity(row, [1.2, 0])["n"] <= 100
    with pytest.raises(ValueError):
        door.swing_drive(row, [0.25, -1.0], "push")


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


def test_reject_missing_retraction_and_early_release():
    from rua_harness.benches.tron2.native_door_audit import latch_cycle

    both = np.arange(22) < 19
    rows = [{"score": {"released": not b}} for b in both]
    angles = np.clip(np.arange(22) - 8, 0, 8)
    press = np.where((np.arange(22) > 4) & both, 21, 0)
    travel = 0.022 * (press > 0)
    assert latch_cycle(rows, angles, press, travel, both)
    assert not latch_cycle(rows, angles, press, travel / 2, both)
    assert not latch_cycle(rows, angles, press, np.roll(travel, 5), both)
    assert not latch_cycle(rows, angles, press, travel, (np.arange(22) < 12))
    assert not latch_cycle(rows, angles, press, travel, np.ones_like(both))
    assert not latch_cycle(rows, angles, press, np.maximum.accumulate(travel), both)
    assert not crossing([])["full_crossing"]


def test_bypass_does_not_turn_into_the_door():
    row = dict(mobile=dict(chassis_pose=[-0.6, 1.6, 0, np.sqrt(0.5), 0, 0, -np.sqrt(0.5)]))
    cmd = door.velocity(row, [-1.6, 1.6], -np.pi / 2)
    assert np.isclose(cmd["vx"], 0) and cmd["vy"] < 0 and np.isclose(cmd["wz"], 0)
    assert cmd["n"] <= 100
    with pytest.raises(ValueError, match="unsafe pull"):
        door.swing_drive(dict(mobile=dict(chassis_pose=[-0.66, -0.06, 0, 1, 0, 0, 0])), [0.269, 0.489], "pull", 100)


def test_leaves_room_to_turn_and_rechecks_leaf_before_passing(monkeypatch):
    target = {"pivot": [0.269, 0.49], "midline": 0.002}

    def state(x, y, a):
        return dict(mobile=dict(chassis_pose=[x, y, 0, np.cos(a / 2), 0, 0, np.sin(a / 2)]))

    readings = iter([-99.0, -81.0])
    monkeypatch.setattr(door, "aperture", lambda frame, target, toward: next(readings))
    samples = iter(
        [
            (-0.33, 1.65, -np.pi / 2),
            (-1.66, 1.65, -np.pi / 2),
            (-1.64, 1.65, -0.93),
            (-1.62, 1.65, -0.56),
            (-1.61, 1.66, -0.46),
            (-1.61, 1.68, -0.37),
            (-1.66, 1.01, -0.02),
            (-1.66, 0.014, 0.0),
        ]
    )
    events = [{}]

    def command(op, **kw):
        assert op == "drive"
        assert max(abs(kw[k]) for k in ("vx", "vy", "wz")) <= 0.276
        if len(events) == 7:
            assert kw["vy"] < -0.1 and kw["wz"] > 0.05
        events.append({})
        return state(*next(samples)), {"head": None}

    with pytest.raises(ValueError, match="swung back"):
        door.enter_room(state(-0.33, 1.49, -1.6), {"head": None}, "pull", target, events, command)
    assert events[-1]["estimated_deg"] == -81.0


def test_turn_never_resumes_outside_a_free_lane():
    state = dict(mobile=dict(chassis_pose=[-0.5, 1.65, 0, 1, 0, 0, 0]))
    with pytest.raises(ValueError, match="turning area"):
        door.bypass_leaf(state, {}, dict(pivot=[0.269, 0.49], midline=0.002), [], None, resume_turn=True)


def test_longitudinal_realign_requires_fresh_visual_clearance(monkeypatch):
    row = {"mobile": {"chassis_pose": [-0.65, -0.01, 0, np.cos(0.06), 0, 0, np.sin(0.06)]}}
    events = [{}]

    def command(op, **kw):
        assert op == "drive" and kw["vx"] < 0
        events.append({})
        return {"mobile": {"chassis_pose": [-1.33, 0.01, 0, 1, 0, 0, 0]}}, {"head": "new"}

    def view(image, target, toward):
        assert image == "new" and toward
        return -81.0

    monkeypatch.setattr(door, "aperture", view)
    with pytest.raises(ValueError, match="lost visual clearance"):
        door.traverse(row, {}, "pull", dict(pivot=[0.269, 0.49], midline=0.002), events, command)
    assert len(events) == 2 and events[-1]["estimated_deg"] == -81.0
