"""Cross-repo regression with actual DACH geometry. No renderer or SDK."""

import os
from pathlib import Path

import numpy as np
import pytest

from rua_harness.kernel.host import CallFailed

ROOT = Path(os.environ.get("TRON2_OEM_ROOT", "../tron2-sim/runtime/build/oem/DACH_TRON2A"))
pytestmark = pytest.mark.skipif(not (ROOT / "mujoco_meshes.json").is_file(), reason="needs local OEM assets")


@pytest.fixture(scope="module")
def preview():
    from rua_harness.benches.tron2.backend import Backend

    backend = Backend(ROOT)
    yield backend
    backend.close()


@pytest.fixture
def robot(preview):
    preview.home()
    for arm in ("left", "right"):
        preview.gripper(arm, "open")
    return preview


def test_standalone_settings_width_and_holding(robot):
    initial = robot.state()
    grip = robot.gripper("left", 0.499, speed=25, force=70)
    state = robot.state()
    assert state["right"] == initial["right"]
    assert state["left"]["gripper_settings"] == {"speed": 25, "force": 70}
    assert state["left"]["opening"] == grip.goal == 0.5
    assert grip.holding is None and grip.width_m == 0.0425
    assert state["left"]["mesh_gap_m"] == pytest.approx(0.043402, abs=1e-5)
    assert state["step"] == initial["step"] + 12
    assert robot.gripper("left", "open").holding is False
    assert robot.state()["left"]["gripper_settings"] == {"speed": 50, "force": 50}


def test_invalid_inputs_do_not_move(robot):
    original = robot.state()
    for invalid in [True, 0.1, 101, -1, None]:
        with pytest.raises(ValueError):
            robot.gripper("right", "close", force=invalid)
        with pytest.raises(ValueError):
            robot.gripper("right", "open", speed=invalid)
    for invalid in [0, 201, True, 1.5]:
        with pytest.raises(ValueError):
            robot.wait(invalid)
    for bad in (dict(contact=True), dict(by=(0, 0, np.nan)), dict(pitch=False), dict(grip=-0.01), dict(path="bad")):
        with pytest.raises(ValueError):
            robot.goto("left", **bad)
    assert robot.state() == original


def test_preview_collision_and_budget_are_atomic(robot, monkeypatch):
    original = robot.state()
    target = [0.47, 0.14, -0.46]
    refused = robot.goto("left", target, dry_run=True)
    assert not refused.reached and "collision" in str(refused)
    with pytest.raises(CallFailed, match="collision") as err:
        robot.goto("left", target)
    assert err.value.kind == "NotExecuted"
    assert not robot.goto("left", [5, 0, 0], dry_run=True).ok
    assert robot.state() == original
    monkeypatch.setattr(robot, "step_limit", robot.step + 1)
    original = robot.state()
    with pytest.raises(CallFailed, match="steps"):
        robot.goto("right", by=(0, 0, 0.02), grip="close")
    assert robot.state() == original


def test_combined_swing_relative_target_and_wait(robot):
    before = robot.state()
    kwargs = dict(xyz=before["right"]["tcp_m"], by=(0, 0, 0.02), path="swing", grip=0.25)
    assert robot.goto("right", **kwargs, dry_run=True).ok
    assert robot.state() == before
    result = robot.goto("right", **kwargs)
    assert result.reached and result.moved and result.path == "swing"
    assert robot.state()["left"] == before["left"]
    assert robot.state()["right"]["opening"] == 0.25
    np.testing.assert_allclose(result.at, np.array(kwargs["xyz"]) + kwargs["by"], atol=0.0002)
    assert robot.wait(2).steps == 2
    assert robot.home("right").ok
    assert robot.state()["right"]["opening"] == 0.25
    assert robot.data.time == pytest.approx(0.04 * robot.step)


def test_top_down_approach_and_return_without_crossing_jaws(robot):
    before = robot.state()
    for arm, sign in (("left", 1), ("right", -1)):
        xyz = (0.47, sign * 0.14, -0.34)
        kwargs = dict(pitch=90, yaw=-90 * sign, roll=0, path="line")
        normal = robot.goto(arm, xyz, **kwargs, dry_run=True)
        slow = robot.goto(arm, xyz, **kwargs, dry_run=True, gentle=True)
        assert slow.reached and slow.steps > normal.steps
        move = robot.goto(arm, xyz, **kwargs)
        assert move.err_mm < 0.2 and move.err_deg < 0.12
        info = robot.state()[arm]
        np.testing.assert_allclose(info["tcp_m"], xyz, atol=0.0002)
        np.testing.assert_allclose(np.subtract(info["tcp_m"], info["sdk_tcp_m"]), [0, 0, -0.03], atol=0.0001)
    assert robot.home().ok
    for arm in ("left", "right"):
        assert robot.state()[arm]["joints_rad"] == before[arm]["joints_rad"]
