import json
from dataclasses import dataclass

import httpx
import numpy as np
import pytest

from rua_harness.benches.tron2.mobile_python import PythonLoop

FRAME = np.zeros((60, 80, 3), np.uint8)


def runner(folder, replies, methods, *, max_calls=8):
    responses = iter(replies)
    inputs = []

    def respond(request):
        inputs.append(json.loads(request.content))
        code, reason = next(responses)
        return httpx.Response(200, json={"choices": [dict(message=dict(content=code), finish_reason=reason)]})

    client = httpx.Client(base_url="http://localhost/v1/", transport=httpx.MockTransport(respond))
    return PythonLoop(client, "Fast-RUA-4B-SFT", folder, methods, max_calls=max_calls), inputs


def test_cells_use_three_views_and_feedback(tmp_path):
    @dataclass
    class Status:
        step: int

    def state():
        result = Status(42)
        result.mobile = {"pose": np.array([0.3, 0.1])}
        return result

    moves = []
    codes = [
        ("s=robot.state()\nprint(s.step)", "stop"),
        (
            "\x60\x60\x60python\nif s.step == 42:\n    robot.base.drive(-s.mobile['pose'][0]/3, n=4)\n\x60\x60\x60",
            "stop",
        ),
    ]
    loop, inputs = runner(tmp_path, codes, {"state": state, "base.drive": lambda vx, n: moves.append((vx, n))})
    first = loop.step("choose", [FRAME] * 3, system="Only Python")
    assert first["output"] == "42"
    assert len(inputs[0]["messages"][1]["content"]) == 4
    assert inputs[0]["messages"][0]["role"] == "system"
    second = loop.step("next", FRAME)
    assert "Feedback: 42" in second["prompt"]
    assert second["error"] is None
    assert second["calls"][0]["method"] == "base.drive"
    assert moves[0][0] == pytest.approx(-0.1)
    assert moves[0][1] == 4
    assert all((tmp_path / item).is_file() for item in first["images"])
    assert json.loads((tmp_path / "python.json").read_text()) == loop.rows


@pytest.mark.parametrize(
    "source",
    [
        "import os",
        "robot.drive();import os",
        "robot.drive();robot.home()",
        "robot.__class__",
        "robot.drive.__globals__",
        "robot.drive.func()",
        "while True: pass",
        "robot.drive(*[1])",
        "robot.drive(**{})",
        "robot.drive(2**100000)",
        "robot.drive('a'*99999)",
        "robot.drive(1e999)",
        "robot.drive();robot.drive()",
        "robot = 1",
        "robot.drive(__import__('os'))",
        "x = [t for t in range(999)]",
        "robot.drive(lambda: 1)",
        "exec('robot.drive()')",
    ],
)
def test_reject_untrusted_cell_before_motion(tmp_path, source):
    moves = []
    loop, _ = runner(tmp_path, [(source, "stop")], {"drive": lambda *a: moves.append(a)}, max_calls=1)
    row = loop.step("choose", FRAME)
    assert row["error"] and not row["calls"] and not moves


def test_truncated_and_failed_requests_are_never_retried(tmp_path):
    def refuse():
        raise ValueError("arm blocked")

    loop, _ = runner(tmp_path, [("robot.goto()", "length"), ("robot.goto();robot.goto()", "stop")], {"goto": refuse})
    first = loop.step("next", FRAME)
    assert first["error"] and not first["calls"]
    second = loop.step("next", FRAME)
    assert "arm blocked" in second["error"] and len(second["calls"]) == 1
    assert json.loads((tmp_path / "python.json").read_text())[-1] == second


def test_nested_measurement_precedes_one_motion(tmp_path):
    targets = []

    def goto(arm, xyz, yaw):
        targets.append([arm, xyz, yaw])
        return {"at": xyz}

    loop, _ = runner(
        tmp_path,
        [("robot.goto('left', xyz=robot.measure('entry'), yaw=-35)", "stop")],
        {"goto": goto, "measure": lambda key: np.array([0.1, 0.2, 0.3])},
        max_calls=2,
    )
    row = loop.step("choose", FRAME)
    assert row["error"] is None
    assert [call["method"] for call in row["calls"]] == ["measure", "goto"]
    assert targets == [["left", [0.1, 0.2, 0.3], -35]]
