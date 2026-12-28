"""Unit tests of per-intent feedback, without model service or scene state."""

import json
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("mujoco")
pytest.importorskip("tron2_sim.oem_mobile")

from rua_harness.benches.tron2 import native_skills as ns
from rua_harness.benches.tron2.native_vision import Candidate
from rua_harness.benches.tron2.native_visual import MetalTop


@pytest.fixture
def fixture(monkeypatch):
    m = Mock()
    m.tcp.return_value = np.array([0.45, 0.1, -0.45])
    m.pad_center.return_value = np.array([0.45, 0.1, -0.455])
    m.lift_range = (0, 0.611)
    m.obstacles.return_value = np.ones((2, 3))
    m.candidates.return_value = []
    row = dict(
        step_id=1,
        base_pose=[0, 0, 1.2, 1, 0, 0, 0],
        mobile={"lift_m": 0.068},
        openings=[1, 1],
        net_jaw_contacts_n=[0, 0, 0, 0],
        requested_openings=[1, 1],
    )
    frames = {name: (None, None, None, np.eye(4)) for name in ("head", "left_wrist", "right_wrist")}
    top = MetalTop("head", (300, 200), (0.45, 0.1, 0.75), 0.92)
    monkeypatch.setattr(ns, "rack_front", lambda *a, **k: (-0.12, np.array([-0.3, 0.3])))
    monkeypatch.setattr(ns, "detect", lambda *a, **k: [])
    monkeypatch.setattr(ns, "side_hint", lambda *a: None)
    monkeypatch.setattr(ns, "camera_barrier", lambda *a: None)
    return ns.Skills(m), row, frames, top


def grip(row):
    row["requested_openings"][0] = 0
    row["openings"][0] = 0.79
    row["net_jaw_contacts_n"][:2] = [18, 11]


def landing(x, y, z):
    return Candidate((20, 30), (x, y, z), (0, 0, 60, 60), 0.14, 0.95)


@pytest.mark.parametrize("intent", ["lift", "extract", "transport", "place", "release", "finish", "other"])
def test_refuse_without_load(fixture, intent):
    skill, *args = fixture
    with pytest.raises(ValueError):
        skill.command(intent, *args)
    skill.motion.check_drive.assert_not_called()


def test_grasp_is_explicit(fixture):
    skill, row, frames, top = fixture
    with pytest.raises(ValueError, match="metal top"):
        skill.command("grasp", row, frames, None)
    assert skill.command("locate", row, frames, top) is None
    assert skill.command("approach", row, frames, top) is None
    assert skill.command("grasp", row, frames, None)["opening"] == 0
    grip(row)
    assert skill.command("grasp", row, frames, None) is None
    json.dumps(skill.info, allow_nan=False)
    row["net_jaw_contacts_n"][1] = 0
    with pytest.raises(ValueError, match="lost"):
        skill.command("transport", row, frames, None)


def test_approach_checks_motion_and_uses_alternate_ik(fixture):
    skill, row, frames, top = fixture
    m = skill.motion
    m.pad_center.return_value = np.array([0.41, 0.1, -0.33])
    m.candidates.return_value = [
        dict(joint_travel_rad=1.1, wrist_xyz=[0.3, 0, 0]),
        dict(joint_travel_rad=1.2, wrist_xyz=[0.4, 0, 0]),
    ]
    m.plan.side_effect = [ValueError("blocked"), Mock(positions=np.zeros((2, 16)), timestamps=np.array([0, 1]))]
    cmd = skill.command("approach", row, frames, top)
    assert cmd["op"] == "move" and cmd["grip"] is None
    assert m.plan.call_count == 2 and m.obstacles.call_count == 3
    assert skill.info["path_rejections"] == ["blocked"]


def test_dock_uses_fresh_depth_and_sweep(fixture):
    skill, row, frames, _ = fixture
    far = MetalTop("head", (301, 201), (0.59, 0.14, 0.68), 0.9)
    cmd = skill.command("grasp", row, frames, far)
    assert cmd["op"] == "drive" and cmd["vx"] > 0 and cmd["lift"] > row["mobile"]["lift_m"]
    assert skill.motion.obstacles.call_count == 3
    points = skill.motion.check_drive.call_args.args[0]
    assert len(points) == cmd["n"]
    assert points[-1, 0] == pytest.approx(cmd["vx"] * cmd["n"] * 0.04)
    skill.motion.check_drive.side_effect = ValueError("wrist collision")
    with pytest.raises(ValueError, match="wrist collision"):
        skill.command("approach", row, frames, far)


def test_transport_honours_clearances_and_observed_table(fixture):
    skill, row, frames, top = fixture
    grip(row)
    assert skill.command("transport", row, frames, top)["lift"] < row["mobile"]["lift_m"]
    row["base_pose"][2] += 0.038
    withdraw = skill.command("transport", row, frames, None)
    assert withdraw["vx"] < 0 and withdraw["vy"] == 0
    row["base_pose"][0] -= 0.31
    with pytest.raises(ValueError, match="no visible table"):
        skill.command("transport", row, frames, None)
    for sign in (-1, 1):
        skill.table = landing(0.14, 0.1 + sign * 0.5, 0.716)
        assert skill.command("transport", row, frames, None)["vy"] * sign > 0
    skill.table = landing(0.14, 0.1, 0.716)
    assert skill.command("transport", row, frames, None) is None
    with pytest.raises(ValueError):
        skill.command("finish", row, frames, None)
    with pytest.raises(ValueError, match="too high"):
        skill.command("release", row, frames, None)
    assert skill.command("place", row, frames, None)["lift"] > row["mobile"]["lift_m"]
    row["base_pose"][2] -= 0.031
    assert skill.command("place", row, frames, None)["opening"] == 1
    with pytest.raises(ValueError):
        skill.command("finish", row, frames, None)
    row.update(openings=[1, 1], requested_openings=[1, 1], net_jaw_contacts_n=[0] * 4)
    assert skill.command("place", row, frames, None) is None
    assert skill.command("finish", row, frames, None) is None


def test_lift_needs_vertical_travel_and_stable_contact(fixture):
    skill, row, frames, top = fixture
    grip(row)
    row["mobile"]["lift_m"] = 0
    with pytest.raises(ValueError, match="vertical travel"):
        skill.command("lift", row, frames, top)
    row["net_jaw_contacts_n"][0] = 0
    with pytest.raises(ValueError, match="asymmetric"):
        skill.command("grasp", row, frames, top)
    skill.motion.check_drive.assert_not_called()


def test_transport_preserves_camera_clearance(fixture, monkeypatch):
    skill, row, frames, top = fixture
    grip(row)
    assert skill.command("grasp", row, frames, top) is None
    row["base_pose"][:3] = [-0.31, 0.5, 1.238]
    skill.table = landing(0.28, 0.6, 0.716)
    monkeypatch.setattr(ns, "camera_barrier", lambda *a: 0.36)
    frames["left_wrist"][3][0, 3] = 0.25
    with pytest.raises(ValueError, match="wrist-camera clearance"):
        skill.command("transport", row, frames, None)
    skill.motion.check_drive.assert_not_called()


def test_corner_is_not_a_landing(fixture):
    skill, row, frames, top = fixture
    grip(row)
    skill.hint = landing(0.45, 0.1, 0.715)
    with pytest.raises(ValueError, match="no clear landing"):
        skill.command("place", row, frames, top)
    assert skill.release is None


def test_payload_surface_excludes_fixture_and_air():
    points = np.array(
        [
            [0.0337, 0, -0.01865],
            [0.032, 0, -0.025],
            [0.028, 0, -0.025],
            [0.028, 0, -0.030],
            [0.024, 0, -0.031],
            [0, 0, -0.042],
            [0, 0, 0.003],
            [0.037, 0, -0.015],
        ]
    )
    np.testing.assert_array_equal(ns.payload_mask(points, np.zeros(3)), [1, 0, 1, 0, 1, 0, 0, 0])


def test_descend_requires_a_clear_payload_path(fixture):
    skill, row, frames, top = fixture
    grip(row)
    assert skill.command("grasp", row, frames, top) is None
    row["base_pose"][2] += 0.038
    skill.table = landing(0.45, 0.1, 0.716)
    load = MetalTop("left_wrist", (40, 50), (0.45, 0.1, 0.788), 0.9)
    skill.motion.obstacles.return_value = np.array([[0.4837, 0.1, -0.46865], [0.45, 0.1, 0.716 - 1.238]])
    skill.command("place", row, frames, top)
    skill.motion.mark_held_samples.assert_not_called()
    skill.command("place", row, frames, load)
    arm, mask = skill.motion.mark_held_samples.call_args.args
    assert arm == "left"
    np.testing.assert_array_equal(mask, [1, 0] * 3)
    skill.motion.obstacles.return_value = np.array([[0.45, 0.1, 0.738 - 1.238]])
    with pytest.raises(ValueError, match="obstacle under"):
        skill.command("place", row, frames, load)
    assert skill.release is None


def test_only_explicit_placement_destination_can_drive(fixture):
    skill, row, frames, top = fixture
    with pytest.raises(ValueError, match="no bilateral grasp"):
        skill.command("place_at", row, frames, top)
    grip(row)
    with pytest.raises(ValueError, match="no clear landing"):
        skill.command("place", row, frames, top)
    assert skill.command("place_at", row, frames, top)["op"] == "drive"
    assert skill.release is None
    skill.table = landing(0.45, 0.1, 0.71)
    assert skill.command("place_at", row, frames, top)["opening"] == 1
