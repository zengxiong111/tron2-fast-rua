"""Offline checks of the cabinet client. No SSH, model server, guest or Isaac runtime."""

import json
import os
import sys
from copy import deepcopy
from pathlib import Path

import pytest

pytest.importorskip("tron2_sim.cabinet")
pytest.importorskip("mujoco")

from tron2_sim.cabinet import Cabinet
from tron2_sim.oem_gripper import DEFAULT_ROOT

from rua_harness.benches.tron2 import cabinet, isaac_cabinet, isaac_rpc
from rua_harness.benches.tron2.backend import PREPARE


def test_mismatched_scene_and_missing_verdict_fail(monkeypatch):
    monkeypatch.setattr(isaac_rpc, "request", lambda *a, **kw: pytest.fail("unexpected RPC"))
    with pytest.raises(SystemExit) as exc:
        isaac_cabinet.main(["--dam-xml", "unused", "--mass", "800"])
    assert exc.value.code != 0
    with pytest.raises(RuntimeError, match="verdict"):
        isaac_cabinet._score(None, {"score": {"success": "false"}}, [])


def test_remote_feedback_and_negative_verdict(monkeypatch, tmp_path):
    xml = Path(os.environ.get("DAM_XML", DEFAULT_ROOT.parents[1] / "DAM_TRON2A/xml/robot.xml"))
    if not xml.is_file() or not (DEFAULT_ROOT / "mujoco_meshes.json").is_file():
        pytest.skip("needs local DAM XML and OEM meshes")
    if sys.platform == "linux" and not (os.getenv("DISPLAY") or os.getenv("MUJOCO_GL") in ("egl", "osmesa")):
        pytest.skip("needs a MuJoCo offscreen renderer")
    base = [-0.16, 0, 1.2666, 1, 0, 0, 0]
    frame = dict(
        step_id=500,
        q=[*PREPARE, 0.78, 0],
        base_pose=base,
        mobile=dict(base_pose=base, lift_m=0, steering_rad=[0] * 4, wheels_rad_s=[0] * 4),
        puck=[*Cabinet().center, 1, 0, 0, 0],
        openings=[1, 1],
        contacts=[0, 0],
        pad_forces_n=[[0, 0], [0, 0]],
        score=dict(success=False, held=False, rise_m=0.0),
    )
    operations = []

    def request(op, **kw):
        if op == "state":
            return deepcopy(frame)
        operations.append(op)
        if op == "drive":
            base[0] += 0.04 * kw["n"] * kw["vx"] + (0.007 if kw["vx"] > 0 else -0.007)
            base[2] = 1.2666 - kw["lift"]
            frame["mobile"]["lift_m"] = kw["lift"]
            frame["step_id"] += (kw["n"] + 20) * 40
        elif op == "move":
            q, t = kw["q"], kw["times"]
            assert kw["grip"] is None and q[0] == frame["q"][:14]
            assert len(q) == len(t) and len(q[-1]) == 14 and t[0] == 0 < t[-1]
            frame["q"][:14] = q[-1]
            frame["step_id"] += round(t[-1] * 1000)
            frame["motion"] = dict(reached=True)
        elif op == "gripper":
            assert kw == dict(arm="left", opening=0, force=80, speed=35)
            frame["openings"][0] = 0.86
            frame["contacts"][0] = 2
            frame["pad_forces_n"][0] = [1, 1]
            frame["step_id"] += 480
        else:
            assert op == "wait" and kw["n"] == 15
            frame["step_id"] += 600
        return deepcopy(frame)

    # A model claiming completion cannot override the remote negative verdict.
    actions = iter("2 DOCK DESCEND CLOSE LIFT WITHDRAW FINISH".split())

    def choose(client, model, rec, turns, prompt, rgb, options, deadline):
        action = next(actions)
        assert action in options and rgb.size
        turns.append({"action": action})
        return action

    monkeypatch.setattr(isaac_rpc, "request", request)
    monkeypatch.setattr(cabinet, "choose", choose)
    code = isaac_cabinet.main(["--dam-xml", str(xml), "--out", str(tmp_path)])
    assert code == 1 and operations == ["drive", "move", "gripper", "move", "drive", "wait"]
    folder = next(tmp_path.glob("isaac_cabinet-*"))
    report = json.loads((folder / "result.json").read_text())
    assert report["success"] is False and report["scene"]["mass"] == 0.5
    assert json.loads((folder / "final.json").read_text())["step_id"] == frame["step_id"]
    states = (folder / "states.jsonl").read_text()
    assert "puck" not in states and "score" not in states and "pad_forces_n" not in states
