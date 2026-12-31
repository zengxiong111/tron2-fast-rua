from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tron2_sim.observation")
from rua_harness.benches.tron2.mobile_line import Cell


class Hand(dict):
    at = np.array([0.3, 0.1, -0.45])


def station(tmp_path):
    pose = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    state = SimpleNamespace(
        left=Hand(contacts=0, opening=1.0), mobile=dict(base_pose=pose, chassis_pose=pose, lift_m=0.0)
    )
    backend = SimpleNamespace(_feedback=dict(step_id=42))
    return Cell(SimpleNamespace(state=lambda: state), backend, None, tmp_path), state


def test_target_moves_in_torso_frame(tmp_path):
    cell, state = station(tmp_path)
    cell.status.update(base="dock", located=True)
    cell.target = np.array([0.47, 0.14, 0.764])
    old = cell.measure("entry")
    state.mobile["base_pose"][0] += 0.02
    state.mobile["base_pose"][2] -= 0.05
    np.testing.assert_allclose(np.subtract(cell.measure("entry"), old), [-0.02, 0, 0.05])
    with pytest.raises(ValueError, match="stale"):
        cell.goto("left", old)


def test_gates_before_motion(tmp_path):
    cell, state = station(tmp_path)
    with pytest.raises(ValueError):
        cell.find("head", 2)
    with pytest.raises(ValueError):
        cell.grip("left", "open")
    with pytest.raises(ValueError):
        cell.finish()
    with pytest.raises(ValueError):
        cell.scan()
    with pytest.raises(ValueError):
        cell.reverse(-0.3)
    with pytest.raises(ValueError):
        cell.raise_by(0.044)
    cell.status["base"] = "dock"
    cell.target = np.array([0.47, 0.14, 0.764])
    with pytest.raises(ValueError):
        cell.goto("left", cell.measure("grasp"))
    assert not cell.events


def test_exit_requires_scan_and_measured_departure(tmp_path, monkeypatch):
    cell, _ = station(tmp_path)
    requests = []
    monkeypatch.setattr("rua_harness.benches.tron2.mobile_line.request", requests.append)
    cell.status.update(base="scanner", released=True)
    with pytest.raises(ValueError):
        cell.navigate("exit")
    assert not requests
    cell.busy = False
    cell.status["code"] = "test"
    monkeypatch.setattr(
        "rua_harness.benches.tron2.mobile_departure.depart",
        lambda robot, **kwargs: dict(retreat_ok=False, reason="short"),
    )
    with pytest.raises(ValueError, match="short"):
        cell.navigate("exit")
    cell.busy = False
    with pytest.raises(ValueError, match="already attempted"):
        cell.navigate("exit")
    assert requests == ["steering_profile"]
    with pytest.raises(ValueError):
        cell.finish()


def test_unloaded_retreat_cannot_repeat_rack_reverse(tmp_path):
    from rua_harness.benches.tron2.mobile_line import retry_grammar

    cell, _ = station(tmp_path)
    cell.status.update(base="scanner", released=True, code="test")
    with pytest.raises(ValueError, match="exit"):
        cell.reverse(-0.30)
    rows = [{"code": "robot.base.move_by(-0.30)"}]
    assert "base.move_by" not in retry_grammar(rows, 1)
    assert "base.move_by" in retry_grammar(rows, 0)
    assert not cell.events


def test_retry_grammar_excludes_failed_slot_and_no_progress_state():
    from rua_harness.benches.tron2.mobile_line import retry_grammar

    rows = [{"code": "robot.find('head', slot=1)"}, {"code": "robot.state()"}]
    grammar = retry_grammar(rows, 2)
    assert '"1"' not in grammar and '"2"' in grammar
    assert '"state()"' not in grammar
    assert all(name in grammar for name in ["base.move_to", "goto", "finish()", "scan()"])
    assert '"state()"' in retry_grammar(rows, 0)
    early_finish = [{"code": "robot.finish()"}]
    assert '"finish()"' not in retry_grammar(early_finish, 1)
    assert '"finish()"' in retry_grammar(early_finish, 0)


def test_only_explicit_finish_is_terminal(tmp_path, monkeypatch):
    cell, state = station(tmp_path)
    cell.status.update(base="scanner", released=True, code="TEST-CC-001")
    requests = []
    monkeypatch.setattr("rua_harness.benches.tron2.mobile_line.request", requests.append)
    monkeypatch.setattr(
        "rua_harness.benches.tron2.mobile_departure.depart",
        lambda robot, **kwargs: dict(retreat_ok=True, reason="pass", reverse_m=0.175),
    )
    with pytest.raises(ValueError):
        cell.scan()
    assert not requests
    feedback = cell.navigate("exit")
    assert requests == ["steering_profile"]
    assert feedback["retreat_m"] == 0.175 and not feedback["done"]
    state.left["contacts"] = 1
    with pytest.raises(ValueError):
        cell.finish()
    assert not cell.status["done"]
    state.left["contacts"] = 0
    assert cell.finish()["done"]
    assert cell.history == ["exit", "finished"]


def test_steering_profile_requires_all_four_wheels_and_no_limit_steps():
    from rua_harness.benches.tron2.mobile_line import steering_ok

    ok = dict(samples=1500, peak_nm=[8.5] * 4, near_limit_steps=[0] * 4)
    assert steering_ok(ok)
    assert not steering_ok(None)
    assert not steering_ok(dict(ok, samples=0))
    assert not steering_ok(dict(ok, peak_nm=[9.99] * 4))
    assert not steering_ok(dict(ok, peak_nm=[8.5] * 3))
    assert not steering_ok(dict(ok, near_limit_steps=[0, 1, 0, 0]))


def test_optical_trim_reobserves_without_steering_the_base(monkeypatch, tmp_path):
    from scipy.spatial.transform import Rotation

    from rua_harness.benches.tron2 import angled_cabinet

    cell, state = station(tmp_path)
    state.left["contacts"] = 2
    measurements = iter((np.array([0.01156, 0.00284]), np.array([0.007, 0.0]), np.array([0.001, 0.001])))
    moves = []

    def dispatch(robot, payload):
        moves.append(payload)
        return SimpleNamespace(result=dict(ok=True, moved=True))

    monkeypatch.setattr(angled_cabinet, "dispatch", dispatch)
    event = {}
    angled_cabinet._register_physx(
        cell.robot,
        event,
        lambda _: (Rotation.identity(), np.zeros(3)),
        [0.30, 0.10],
        np.zeros(3),
        0.015,
        lambda: next(measurements),
        arm_trim=True,
    )
    assert len(moves) == 2
    assert len(event["optical"]) == 3
    targets = [row["call"]["args"]["xyz"] for row in event["optical"][:-1]]
    assert targets[1][0] - targets[0][0] == pytest.approx(0.007)
    command = event["optical"][0]["call"]
    assert command["tool"] == "goto"
    assert command["args"]["xyz"][2] == pytest.approx(-0.446)
    assert "segments" not in event
