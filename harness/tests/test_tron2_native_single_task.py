"""Check the model boundary without running a robot, model or Isaac."""

import base64
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest

from rua_harness.benches.tron2 import native_single_task as task
from rua_harness.benches.tron2.native_single_audit import verify

IMAGES = (b"H", b"L", b"R")
ARM = '{"op":"arm","arm":"right","forward_mm":13,"left_mm":-4,"up_mm":7,"pitch_deg":11,"yaw_deg":-33,"roll_deg":9}'
BASE = '{"op":"base","forward_mm":19,"left_mm":-23,"up_mm":-12}'
FINISH = '{"op":"finish"}'


def test_one_instruction_and_unchanged_jpeg_payloads():
    body = task.request_body("model", [(IMAGES, ARM), (IMAGES[::-1], None)])
    assert not {"tools", "tool_choice", "system"} & body.keys()
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    msgs = body["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[1]["content"] == ARM
    parts = msgs[0]["content"] + msgs[2]["content"]
    assert [p["text"] for p in parts if "text" in p] == [
        "Take the metal workpiece out of the cabinet and place it on the wooden table."
    ]
    images = [base64.b64decode(p["image_url"]["url"].split(",")[1]) for p in parts if "image_url" in p]
    assert images == [*IMAGES, *IMAGES[::-1]]
    first = task.request_body("model", [(IMAGES, None)])
    assert body["grammar"] == first["grammar"] == task.GRAMMAR
    assert "grammar" not in task.request_body("model", [(IMAGES, None)], free=True)


@pytest.mark.parametrize(
    "out",
    [
        "move()",
        '{"op":"stop","op":"finish"}',
        '{"op":"base"}',
        '{"op":"finish","q":[]}',
        '{"op":"CLOSE"}',
        "null",
        "[]",
        ARM.replace("13", "true"),
        BASE.replace("19", "1.0"),
        ARM.replace('"right"', '"other"'),
        BASE.replace("19", "NaN"),
        '{"op":"pixel","arm":"left","camera":"top","x1000":0,"y1000":0,"offset_z_mm":0,"pitch_deg":0,"yaw_deg":0,"roll_deg":0}',
    ],
)
def test_never_repair_or_execute_text(out):
    with pytest.raises(ValueError):
        task.parse_action(out)


class Bridge:
    def __init__(self):
        self.calls = []

    def capture(self, directory, index):
        directory.mkdir(exist_ok=True)
        for name, data in zip(task.CAMERAS, IMAGES, strict=True):
            (directory / f"{index:03d}-{name}.jpg").write_bytes(data + bytes([index]))
            np.savez(
                directory / f"{index:03d}-{name}.npz", step_id=10 * index, rgb=np.ones((2, 3, 3)), depth=np.ones((2, 3))
            )
        self.step = 10 * index
        row = dict(step_id=self.step, q=[678], openings=[0.9, 0.6])
        (directory / f"{index:03d}.json").write_text(json.dumps(row))
        return row, {}

    def call(self, op, **kwargs):
        self.calls.append(dict(op=op, **kwargs))
        return {"step_id": self.step + 1, "motion": {"reached": True}}


def episode(tmp_path, replies, *, free=False):
    bodies, bridge, servo = [], Bridge(), Mock()
    servo.command.side_effect = [ValueError("private refusal"), dict(op="drive", n=4)]

    def post(req):
        bodies.append(req.content)
        message = {"content": replies[len(bodies) - 1], "role": "assistant"}
        return httpx.Response(200, json={"choices": [dict(message=message, finish_reason="stop")]})

    args = SimpleNamespace(
        out=tmp_path / "out", model="test", timeout=20, steps=5, free=free, temperature=0, seed=1, history=3
    )
    with httpx.Client(base_url="http://model/v1/", transport=httpx.MockTransport(post)) as client:
        result = task.run(args, bridge, client, servo)
    events = json.loads((args.out / "events.json").read_text())
    assert [e["request_sha256"] for e in events] == [hashlib.sha256(b).hexdigest() for b in bodies]
    return result, bridge.calls, events, [json.loads(b) for b in bodies]


def test_no_fallback_after_rejection_or_early_finish(tmp_path):
    result, calls, events, bodies = episode(tmp_path, [ARM, BASE, FINISH])
    assert result == dict(reason="finish", calls=3, commands=1, rejected=1, final_step=30)
    assert calls == [dict(op="drive", n=4), dict(op="wait", n=17)]
    assert events[0]["reject"] == "private refusal"
    assert len({b["grammar"] for b in bodies}) == 1
    assert "private refusal" not in json.dumps(bodies)
    assert "openings" not in json.dumps(bodies)
    assert bodies[1]["messages"][1]["content"] == ARM


def test_calibration_mismatch_aborts_before_inference_or_motion(tmp_path):
    args = SimpleNamespace(
        out=tmp_path / "out", model="test", timeout=20, steps=1, free=False, temperature=0, seed=1, history=0
    )
    bridge, client, servo = Bridge(), Mock(), Mock()
    servo.motion.update.side_effect = ValueError("camera calibration mismatch")
    with pytest.raises(ValueError, match="calibration mismatch"):
        task.run(args, bridge, client, servo)
    client.send.assert_not_called()
    servo.command.assert_not_called()
    assert not bridge.calls


def test_free_form_plan_does_not_trigger_motion(tmp_path):
    result, calls, _, bodies = episode(tmp_path, ["I will move it"], free=True)
    assert result["reason"] == "no_motor_command" and result["commands"] == 0
    assert calls == [dict(op="wait", n=17)]
    assert "grammar" not in bodies[0]


def test_audit_replays_history_and_detects_tampering(tmp_path):
    episode(tmp_path, [ARM, BASE, FINISH])
    root = tmp_path / "out"
    assert verify(root)["requests_verified"] == 3
    events_path = root / "events.json"
    events = json.loads(events_path.read_text())
    events[1]["request_sha256"] = "0" * 64
    events_path.write_text(json.dumps(events))
    with pytest.raises(ValueError, match="request digest mismatch"):
        verify(root)
    (root / "frames/000-left_wrist.jpg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed JPEG"):
        verify(root)
