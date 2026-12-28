"""No renderer or Isaac client is needed for the single-task motor adapter."""

import os
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("mujoco")
pytest.importorskip("tron2_sim.oem_mobile")

from tron2_sim.oem_gripper import DEFAULT_ROOT
from tron2_sim.oem_runtime import PREPARE

from rua_harness.benches.tron2.native_servo import CAMERAS, Servo

BASE = dict(op="base", forward_mm=120, left_mm=-50, up_mm=30)
ARM = dict(op="arm", arm="right", forward_mm=25, left_mm=5, up_mm=-20, pitch_deg=6, yaw_deg=-4, roll_deg=2)
PIXEL = dict(
    op="pixel",
    arm="left",
    camera="right_wrist",
    x1000=750,
    y1000=250,
    offset_z_mm=12,
    pitch_deg=7,
    yaw_deg=-33,
    roll_deg=23,
)


def sensor_data():
    row = dict(
        base_pose=[0.5, 0.3, 1, np.sqrt(0.5), 0, 0, np.sqrt(0.5)],
        mobile=dict(lift_m=0.06, steering_rad=[0.0] * 4),
        openings=[1, 1],
        q=[*PREPARE, 0.78, 0],
    )
    frames = {}
    for camera in CAMERAS:
        transform = np.eye(4)
        frames[camera] = (np.zeros((5, 9, 3), np.uint8), np.full((5, 9), 3.0), np.diag([20, 20, 1]), transform)
    return row, frames


@pytest.fixture
def adapter():
    servo = Servo.__new__(Servo)
    servo.motion = m = Mock()
    m.lift_range = (0.0, 0.611)
    m.obstacles.return_value = np.empty((0, 3))
    m.pad_center.return_value = np.array([0.45, 0.1, -0.36])
    m.angles.return_value = (17, -6, 4)
    m.plan_pad.return_value = Mock(positions=np.zeros((2, 14)), timestamps=np.array([0.0, 0.4]))
    return servo


def test_drive_preserves_both_distances_and_slide(adapter):
    row, frames = sensor_data()
    cmd = adapter.command(BASE, row, frames)
    assert cmd["op"] == "drive" and cmd["lift"] == pytest.approx(0.03)
    assert 1 <= cmd["n"] <= 100 and cmd["wz"] == 0
    assert np.hypot(cmd["vx"], cmd["vy"]) <= 0.15
    np.testing.assert_allclose(np.array([cmd["vx"], cmd["vy"]]) * cmd["n"] * 0.04, [0.12, -0.05])
    sweep = adapter.motion.check_drive.call_args.args[0]
    np.testing.assert_allclose(sweep[-1], [0.12, -0.05, 0.03])
    np.testing.assert_allclose(sweep[0, 2], 0.12 * 0.04)
    assert adapter.motion.obstacles.call_count == 3
    cmd = adapter.command(dict(BASE, left_mm=0, forward_mm=0, up_mm=-120), row, frames)
    assert cmd["n"] == 25 and cmd["vx"] == cmd["vy"] == 0 and cmd["lift"] == pytest.approx(0.18)


def test_pixel_uses_selected_camera_depth_without_search(adapter):
    row, frames = sensor_data()
    _, depth, _, transform = frames["right_wrist"]
    depth[1, 6] = 0.8
    transform[:3, 3] = [0.16, 0.71, -0.16]
    cmd = adapter.command(PIXEL, row, frames)
    assert cmd["op"] == "move" and cmd["grip"] is None
    side, target, angles = adapter.motion.plan_pad.call_args.args
    assert side == "left"
    np.testing.assert_allclose(target, [0.45, 0.1, -0.348])
    np.testing.assert_array_equal(angles, [7, -33, 23])
    depth[1, 6] = 0
    with pytest.raises(ValueError, match="no depth"):
        adapter.command(PIXEL, row, frames)
    assert adapter.motion.plan_pad.call_count == 1
    adapter.motion.candidates.assert_not_called()


@pytest.mark.parametrize(
    "action",
    [
        dict(BASE, forward_mm=700),
        dict(BASE, up_mm=70),
        dict(BASE, left_mm=0, forward_mm=0, up_mm=0),
        dict(BASE, left_mm=True),
        dict(ARM, yaw_deg=181),
        dict(ARM, up_mm=650),
        dict(PIXEL, camera="overhead"),
        dict(PIXEL, x1000=-1),
        dict(PIXEL, y1000=1001),
        dict(op="gripper", arm="right", opening_pct=101),
        dict(op="gripper", arm="left", opening_pct=3.5),
        dict(op="gripper", arm="left", opening_pct=10, extra=0),
        dict(op="gripper", arm="other", opening_pct=15),
        dict(op="goto"),
    ],
)
def test_invalid_request_has_no_alternate_move(adapter, action):
    with pytest.raises(ValueError):
        adapter.command(action, *sensor_data())
    adapter.motion.plan_pad.assert_not_called()
    adapter.motion.check_drive.assert_not_called()


def test_relative_motion_and_independent_gripper(adapter):
    result = adapter.command(ARM, *sensor_data())
    assert result["op"] == "move" and result["grip"] is None
    side, target, angles = adapter.motion.plan_pad.call_args.args
    assert side == "right"
    np.testing.assert_allclose(target, [0.475, 0.105, -0.38])
    np.testing.assert_allclose(angles, [23, -10, 6])
    cmd = adapter.command(dict(op="gripper", arm="right", opening_pct=47), *sensor_data())
    assert cmd == dict(op="gripper", arm="right", opening=0.47, force=80, speed=35)
    assert adapter.motion.plan_pad.call_count == 1


def test_real_ik_preserves_other_arm_and_checks_sweep():
    dam = Path(os.environ.get("DAM_XML", DEFAULT_ROOT.parents[1] / "DAM_TRON2A/xml/robot.xml"))
    if not dam.is_file() or not (DEFAULT_ROOT / "mujoco_meshes.json").is_file():
        pytest.skip("needs local DAM XML and OEM meshes")
    servo = Servo(dam)
    row, frames = sensor_data()
    m = servo.motion
    m.update(row)
    before = m.pad_center("right")
    with patch.object(m, "candidates", side_effect=AssertionError), patch.object(m, "plan", wraps=m.plan) as plan:
        cmd = servo.command(ARM, row, frames)
        assert plan.call_args.kwargs["approach"] is False
    assert cmd["q"][-1][:7] == row["q"][:7]
    row["q"][:14] = cmd["q"][-1]
    m.update(row)
    np.testing.assert_allclose(m.pad_center("right") - before, [0.025, 0.005, -0.02], atol=0.00025)
    offset = np.array([0.15, 0.0, 0.0])
    wrist = m._robot.data.body("wrist_roll_R_Link").xpos
    m.update(dict(row, obstacle_points_base=[wrist + offset]))
    with pytest.raises(ValueError, match="obstacle"):
        m.check_drive([offset])
    # Only a closing gripper with both fingers loaded gets a local exception.
    touch = dict(row, requested_openings=[0, 0], net_jaw_contacts_n=[0, 12, 15, 15])
    m.account_for_contact(touch)
    zones = m._robot.contact_zones
    assert len(zones) == 2
    for geom, (centre, radius) in zones.items():
        body = m._robot.model.body(m._robot.model.geom_bodyid[geom]).name
        assert body.startswith("grasper_R_jaw_")
        np.testing.assert_allclose(centre, m.pad_center("right"))
        assert radius == m._half_gap
    with pytest.raises(ValueError, match="obstacle"):
        m.check_drive([offset])
    with pytest.raises(ValueError, match="bilateral"):
        m.mark_held_samples("left", np.ones(1, dtype=bool))
    with pytest.raises(ValueError, match="outside gripper"):
        m.mark_held_samples("right", np.ones(1, dtype=bool))
    m.update(dict(row, obstacle_points_base=[m.pad_center("right")]))
    m.account_for_contact(touch)
    m.mark_held_samples("right", np.ones(1, dtype=bool))
    assert len(m._robot.held_samples) == 2 and m._robot.held_samples.keys() == m._robot.contact_zones.keys()
    m.update(row)
    assert not m._robot.held_samples
    assert not m._robot.contact_zones
