"""Verify model inputs, free choices, grounding gate and feedback without Isaac."""

import base64
import json
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import httpx
import numpy as np
import pytest

from rua_harness.benches.tron2 import native_grounded as g
from rua_harness.benches.tron2.native_grounded_audit import verify
from rua_harness.benches.tron2.native_single_task import GRAMMAR, request_body

IMAGES = [b"head", b"left", b"right"]
PLAN = {
    "object": "metal workpiece",
    "head_point_2d": [500, 500],
    "destination": "wooden table",
    "robot_actions": ["pick up the metal workpiece from the cabinet", "carry it to the table", "place it on the table"],
}


def test_wire_contains_only_one_task_then_unmodified_views():
    body = g.query("model", IMAGES)
    assert set(body) == {"model", "temperature", "seed", "messages", "max_tokens", "grammar", "chat_template_kwargs"}
    first = body["messages"]
    assert len(first) == 1 and first[0]["role"] == "user"
    text, *jpg = first[0]["content"]
    assert text == {"type": "text", "text": g.TASK}
    assert [base64.b64decode(c["image_url"]["url"].split(",")[1]) for c in jpg] == IMAGES
    for term in ("pick", "move", "grasp", "lift", "place", "table", "yaw", "mm", "cabinet", "metal"):
        assert term not in g.GRAMMAR
    old = request_body("model", [(IMAGES, None)])
    new = request_body("model", [(IMAGES, None)], task_first=True)
    assert new["grammar"] == old["grammar"] == GRAMMAR
    assert new["messages"] == first
    assert old["messages"][0]["content"] == [*jpg, text]


@pytest.mark.parametrize(
    "actions, intents",
    [
        (PLAN["robot_actions"], ["grasp", "transport", "place_at"]),
        (["release", "lift the part"], ["release", "lift"]),
        (["approach the disk"], ["approach"]),
        (["finish"], ["finish"]),
        (["place"], ["place"]),
        (["place on table"], ["place_at"]),
    ],
)
def test_no_reordering_or_insertion(actions, intents):
    click, plan = g.parse_plan(json.dumps(dict(PLAN, robot_actions=actions)))
    assert click == dict(camera="head", x1000=500, y1000=500)
    assert intents == plan


@pytest.mark.parametrize(
    "overrides",
    [
        {"object": "shelf"},
        {"destination": "floor"},
        {"head_point_2d": [True, 4]},
        {"head_point_2d": [-2, 4]},
        {"robot_actions": []},
        {"robot_actions": ["pick", "do not place"]},
        {"robot_actions": ["pick up the disk and drop it"]},
        {"robot_actions": ["release into cabinet"]},
        {"robot_actions": ["drive 40 cm"]},
        {"fallback": True},
    ],
)
def test_fail_closed(overrides):
    with pytest.raises(ValueError):
        g.parse_plan(json.dumps(PLAN | overrides))


class Bridge:
    def __init__(self):
        self.calls = []

    def capture(self, folder, i):
        folder.mkdir(exist_ok=True)
        step = 100 * i
        idx = np.arange(101) - 50
        r = np.hypot(idx, idx[:, None])
        rgb = np.full((101, 101, 3), 160, dtype=np.uint8)
        rgb[r < 17] = 79
        b = cv2.imencode(".jpg", rgb)[1].tobytes()
        rgb = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
        depth = np.where(r < 17, 1.0, 1.03)
        k = np.array([[500, 0, 50], [0, 500, 50], [0, 0, 1]])
        t = np.diag([1, -1, -1, 1])
        row = dict(step_id=step)
        (folder / f"{i:03d}.json").write_text(json.dumps(row))
        for name in g.CAMERAS:
            stem = folder / f"{i:03d}-{name}"
            stem.with_suffix(".jpg").write_bytes(b)
            np.savez(stem.with_suffix(".npz"), rgb=rgb, depth=depth, K=k, T=t, step_id=step)
        return row, dict.fromkeys(g.CAMERAS, (rgb, depth, k, t))

    def call(self, op, **kw):
        self.calls.append(op)
        return {"step_id": 100 * len(self.calls) - 1}


def simulate(tmp_path, plan):
    args = SimpleNamespace(out=tmp_path / "out", model="test", seed=42, steps=8)
    bridge = Bridge()
    calls = []
    skills = Mock()

    def command(intent, row, frames, top):
        skills.info = {"step_id": row["step_id"], "intent": intent}
        calls.append(intent)
        if len(calls) in (1, 3):
            return {"op": "move"}
        return None

    skills.command.side_effect = command

    def respond(req):
        return httpx.Response(
            200,
            json={"model": "test", "choices": [{"message": {"content": json.dumps(plan)}, "finish_reason": "stop"}]},
        )

    with httpx.Client(base_url="http://offline.invalid", transport=httpx.MockTransport(respond)) as client:
        end = g.run(args, bridge, client, skills)
    assert verify(args.out)["reason"] == end["reason"]
    return bridge, calls, end


def test_correct_confirmation_and_audit(tmp_path):
    bridge, calls, end = simulate(tmp_path, PLAN)
    assert calls == ["grasp", "grasp", "transport", "transport", "place_at"]
    assert end["commands"] == 2 and end["completed_intents"] == 3
    assert bridge.calls == ["move", "move", "wait"]
    file = tmp_path / "out/events.json"
    events = json.loads(file.read_text())
    events[1]["checks"][0]["intent"] = "place"
    file.write_text(json.dumps(events))
    with pytest.raises(ValueError, match="intent"):
        verify(file.parent)


@pytest.mark.parametrize("bad", [{"head_point_2d": [130, 230]}, {"robot_actions": ["pick", "invent"]}])
def test_no_fallback_on_wrong_surface_or_bad_plan(tmp_path, bad):
    bridge, calls, end = simulate(tmp_path, PLAN | bad)
    assert end["reason"] == "refused" and bridge.calls == ["wait"] and not calls


def test_offline_probe_only_moves_the_sentence(tmp_path):
    from rua_harness.benches.tron2.native_grounded_probe import compare

    Bridge().capture(tmp_path / "frames", 0)
    queries = []

    def respond(req):
        queries.append(json.loads(req.content))
        return httpx.Response(
            200,
            json=dict(
                model="m",
                usage=dict(prompt_tokens=935),
                choices=[dict(message=dict(content=json.dumps(PLAN)), finish_reason="stop")],
            ),
        )

    with httpx.Client(base_url="http://offline.invalid", transport=httpx.MockTransport(respond)) as client:
        records, points = compare(client, tmp_path, [0], "m")
    assert [row["task_first"] for row in records] == [False, True]
    assert records[0]["input_sha256"] == records[1]["input_sha256"]
    assert points[0] == points[1] == {"frame": 0, "camera": "head", "norm1000": [500, 500]}
    parts = queries[0]["messages"][0]["content"]
    parts.insert(0, parts.pop())
    assert queries[0] == queries[1]
