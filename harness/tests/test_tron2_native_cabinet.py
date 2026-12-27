"""Sensor and policy checks without assets, a model service, SSH or a simulator."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("mujoco")
pytest.importorskip("tron2_sim.oem_mobile")

from rua_harness.benches.tron2 import native_cabinet as task


@pytest.mark.parametrize("yaw,origin,setback", [(31, [1.9, -3.1, 4.0], 0.105), (-82, [-2, 5, -1.5], 0.196)])
def test_shelf_edge_from_oblique_depth(yaw, origin, setback):
    # Render a horizontal support under a measured top point. The camera sees
    # the surface obliquely, so optical depth varies across the shelf.
    k = np.array([[311, 0, 148.2], [0, 371, 93.8], [0, 0, 1]])
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xz", [155, yaw], degrees=True).as_matrix()
    pose[:3, 3] = origin
    heading = pose[:3, 0]
    v, u = np.indices((200, 310))
    rays = (np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(k).T) @ pose[:3, :3].T
    depth = -0.85 / rays[..., 2]
    source = origin + depth[100, 155] * rays[100, 155] + [0, 0, task.HEIGHT]
    delta = origin + depth[..., None] * rays - source
    # Off-axis clutter extends closer than the shelf edge. A few central
    # outliers and invalid samples should not move the estimate either.
    central = abs(delta @ [-heading[1], heading[0], 0]) < 0.14
    depth[central & (delta @ heading < -setback)] = 0
    depth[99, 50] = -0.85 / rays[99, 50, 2]
    depth[::11, :] = np.nan
    frame = (None, depth, k, pose)
    assert task.rack_front(frame, source, heading) == pytest.approx(-setback, abs=0.006)
    depth.fill(0)
    with pytest.raises(ValueError):
        task.rack_front(frame, source, heading)


def test_grip_needs_both_left_forces_and_a_partially_closed_commanded_grip():
    row = dict(net_jaw_contacts_n=[4, 6, 9, 9], openings=[0.8, 0.8], requested_openings=[0.0, 0.0])
    assert task.grip_detected(row)
    for change in (
        dict(net_jaw_contacts_n=[0, 6, 9, 9]),
        dict(net_jaw_contacts_n=[4, 0, 9, 9]),
        dict(openings=[0.0, 0.8]),
        dict(openings=[1.0, 0.8]),
        dict(requested_openings=[1.0, 0.0]),
    ):
        assert not task.grip_detected(dict(row, **change))


@pytest.fixture
def policy(tmp_path, monkeypatch):
    monkeypatch.setattr(task, "NativeMotion", Mock())
    args = SimpleNamespace(out=tmp_path, dam_xml="unused", timeout=10, steps=10, model="offline")
    bridge = Mock()
    bridge.call.return_value = {"step_id": 10}
    p = task.Policy(args, bridge, None)
    p.obs = {}
    p.context = "Hand clear, gripper open."
    p.open, p.holding, p.inside = True, False, False
    p.clearance, p.slide = 0.3, 0.06
    p.goal = None
    return p


def test_model_can_explore_in_either_direction_without_docking_first(policy):
    def choose(kind, prompt, options, *args, **kwargs):
        if kind == "action":
            assert {"LEFT", "RIGHT", "DOCK", "STOP"} <= set(options)
            return "RIGHT"
        assert kind == "distance" and len(options) > 1
        return options[0]

    policy.ask = choose
    assert policy.execute(policy.action())
    assert policy.bridge.call.call_count == 1
    command = policy.bridge.call.call_args
    assert command.args == ("drive",) and command.kwargs["vy"] < 0
    assert command.kwargs["vx"] == 0
    assert policy.execute("LEFT")
    assert policy.bridge.call.call_args.kwargs["vy"] > 0


def test_contact_and_support_guards_prevent_motor_calls(policy):
    with pytest.raises(task.Unsafe):
        policy.execute("CLOSE")
    policy.open, policy.holding, policy.rise = False, True, 0.04
    policy.clearance = -0.02
    with pytest.raises(task.Unsafe):
        policy.execute("LEFT")
    policy.part = np.array([2.1, -3.2, 1.8])
    policy.table = SimpleNamespace(xyz=policy.part - [0, 0, task.HEIGHT + 0.006])
    for policy.over, policy.gap in [(False, 0.006), (True, 0.15), (True, -0.08)]:
        with pytest.raises(task.Unsafe):
            policy.execute("OPEN")
    policy.bridge.call.assert_not_called()

    policy.over, policy.gap = True, 0.006
    assert policy.execute("OPEN")
    command = policy.bridge.call.call_args
    assert command.args == ("gripper",) and command.kwargs["opening"] == 1
    np.testing.assert_allclose(policy.release, policy.table.xyz + [0, 0, task.HEIGHT])


def test_bridge_feedback_allowlist():
    from rua_harness.benches.tron2.native_io import validate_feedback

    validate_feedback({"q": [0] * 16, "mobile": {"lift_m": 0.0}, "motion": {"status": "reached"}})
    for row in (
        {"puck": []},
        {"mobile": {"placement": []}},
        {"motion": {"score": 3}},
        {"frames": {"head": {"depth": [], "pose_answer": []}}},
    ):
        with pytest.raises(RuntimeError):
            validate_feedback(row)


def test_finish_cannot_certify_a_closed_grip(policy):
    policy.holding = True
    with pytest.raises(task.Unsafe, match="still gripping"):
        policy.execute("FINISH")
    policy.bridge.call.assert_not_called()
    assert not policy.execute("STOP")
