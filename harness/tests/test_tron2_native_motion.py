"""Offline robot-only planning, with measured poses and synthetic RGB-D points."""

import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("tron2_sim.oem_mobile")

from tron2_sim import WristLimit
from tron2_sim.deployment import pose_matrix
from tron2_sim.oem_camera import camera_pose_cv, camera_profile
from tron2_sim.oem_gripper import DEFAULT_ROOT
from tron2_sim.oem_runtime import PREPARE

from rua_harness.benches.tron2.native_motion import NativeMotion

TARGET = np.array([0.478, 0.14, -0.445])


@pytest.fixture(scope="module")
def planner():
    dam = Path(os.environ.get("DAM_XML", DEFAULT_ROOT.parents[1] / "DAM_TRON2A/xml/robot.xml"))
    if not dam.is_file() or not (DEFAULT_ROOT / "mujoco_meshes.json").is_file():
        pytest.skip("needs local DAM XML and OEM meshes")
    with patch("mujoco.Renderer", side_effect=AssertionError("no rendering in robot-only IK")):
        yield NativeMotion(dam)


def feedback():
    return dict(q=[*PREPARE, 0.78, 0], openings=[1, 1], mobile_q=[0.06, *([0] * 8)])


@pytest.mark.parametrize("name", ["D405_L", "D405_R", "plate_L", "plate_R"])
def test_wrist_hardware_blocks_chassis_sweep(planner, name):
    planner.update(feedback())
    robot = planner._robot
    geom = robot.model.geom(name)
    assert geom.id in robot.colliders
    assert robot.model.body(geom.bodyid[0]).name == f"wrist_roll_{name[-1]}_Link"
    shift = np.array([0.15, 0.0, 0.0])
    target = robot.data.geom(name).xpos + shift
    planner.update(dict(feedback(), obstacle_points_base=[target]))
    # Isolate this box so a neighbouring gripper mesh cannot make the test pass.
    with patch.object(robot, "colliders", np.array([geom.id])):
        planner.check_drive([np.zeros(3)])
        with pytest.raises(ValueError, match="obstacle"):
            planner.check_drive([shift])


def test_camera_check_uses_current_base_and_rejects_misaligned_exposure(planner):
    state = dict(feedback(), base_pose=[0.12, -0.05, 1.2, 0.8, 0, 0, 0.6])
    planner.update(state)
    robot = planner._robot
    frames = {}
    for name, info in camera_profile(robot.model)["cameras"].items():
        transform = pose_matrix(state["base_pose"]) @ camera_pose_cv(robot.model, robot.data, name)
        depth = np.zeros(info["image_size"][::-1])
        frames[name] = (None, depth, np.array(info["camera_matrix"]), transform)
    planner.update(state, frames=frames)
    for name, index in [("head", 2), ("left_wrist", 3), ("right_wrist", 3)]:
        changed = list(frames[name])
        changed[index] = changed[index].copy()
        changed[index][0, -1] += 0.001
        with pytest.raises(ValueError, match=f"{name} calibration mismatch"):
            planner.update(state, frames={**frames, name: changed})
        with pytest.raises(ValueError, match="update"):
            planner.tcp()
    with pytest.raises(ValueError, match="all three cameras"):
        planner.update(state, frames={"head": frames["head"]})


@pytest.mark.parametrize("arm,sign,hold", [("left", 1, slice(7, 14)), ("right", -1, slice(0, 7))])
def test_candidates_follow_observation_and_plan_one_arm(planner, arm, sign, hold):
    state = feedback()
    planner.update(state)
    target = TARGET * [1, sign, 1]
    before = planner.tcp(arm)
    choices = planner.candidates(target, arm)
    assert len({c["pitch"] for c in choices}) > 1
    assert len({c["yaw"] for c in choices}) > 1
    choice = choices[0]
    assert all(c["arm"] == arm and np.linalg.norm(c["xyz"] - target) < 0.02 for c in choices)
    plan = planner.plan(choice)
    np.testing.assert_array_equal(plan.positions[0], state["q"][:14])
    np.testing.assert_array_equal(
        plan.positions[:, hold], np.broadcast_to(plan.positions[0, hold], plan.positions[:, hold].shape)
    )
    np.testing.assert_array_equal(before, planner.tcp(arm))
    assert np.all(np.diff(plan.timestamps) >= 0.04 - 1e-9)
    assert np.max(np.abs(np.diff(plan.positions, axis=0)) / np.diff(plan.timestamps)[:, None]) <= 0.8
    WristLimit().validate_path(plan)
    state["q"][:14] = plan.positions[-1]
    planner.update(state)
    np.testing.assert_allclose(planner.tcp(arm), choice["xyz"], atol=0.0002)


def test_only_robot_feedback_and_visual_points(planner):
    state = feedback()
    planner.update(state)
    before = planner.candidates(TARGET)
    # The caller may also have evaluator-only keys. Never read them for planning.
    planner.update(
        dict(state, puck=object(), score=object(), pad_forces_n=object(), base_pose=[0.2, 0.1, 1.0, 1, 0, 0, 0])
    )
    assert before == planner.candidates(TARGET)
    shift = np.array([-0.012, 0.005, 0.004])
    after = planner.candidates(TARGET + shift)
    matched = next(c for c in after if c["pitch"] == before[0]["pitch"] and c["yaw"] == before[0]["yaw"])
    np.testing.assert_allclose(np.subtract(matched["xyz"], before[0]["xyz"]), shift)
    planner.update(dict(state, obstacle_points_base=[before[0]["wrist_xyz"]]))
    with pytest.raises(ValueError, match="obstacle"):
        planner.plan(before[0])
    assert before[0] not in planner.candidates(TARGET)


def test_reject_invalid_input_and_unreachable(planner):
    planner.update(feedback())
    with pytest.raises(ValueError):
        planner.plan(dict(xyz=[5, 0, 0], pitch=30, yaw=0, roll=0))
    with pytest.raises(ValueError):
        planner.candidates([np.nan, 0, 0])
    with pytest.raises(ValueError):
        planner.update(dict(feedback(), obstacle_points_base=[[0, np.nan, 1]]))
    with pytest.raises(ValueError, match="update"):
        planner.tcp()


def test_obstacles_from_aligned_depth(planner):
    pytest.importorskip("cv2")
    # Three clusters in an optical image: a top surface, background and robot.
    base = np.array([0.11, 0.2, 1.2])
    pose = [*base, 1, 0, 0, 0]
    state = dict(feedback(), base_pose=pose)
    planner.update(state)
    rgb = np.zeros((25, 25, 3), dtype=np.uint8)
    depth = np.ones((25, 25))
    depth[10:15, 10:15] = 0.8
    depth[0, 0] = np.nan
    depth[0, 1] = 0
    k = np.array([[180.0, 0, 12], [0, 180.0, 12], [0, 0, 1.0]])
    transform = np.eye(4)
    transform[:3, :3] = np.diag([1, -1, -1])
    transform[:3, 3] = base + TARGET + [0, 0, 0.8]
    frame = (rgb, depth, k, transform)
    pts = planner.obstacles(frame, base + TARGET)
    assert len(pts) > 0 and np.isfinite(pts).all()
    np.testing.assert_allclose(pts[:, 2], TARGET[2] - 0.2, atol=1e-8)
    # A real FK-linked mesh centre must be filtered out of an otherwise empty image.
    wrist = planner._robot.data.body("wrist_roll_L_Link").xpos
    transform[:3, 3] = base + wrist + [0, 0, 1]
    depth[:] = 0
    depth[12, 12] = 1.0
    assert planner.obstacles(frame, base + TARGET).shape == (0, 3)
    planner.update(feedback())
    with pytest.raises(ValueError, match="base_pose"):
        planner.obstacles(frame, base + TARGET)
