"""Isolate the model boundary. Real dynamics are exercised with --agent."""

import json
import time
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from rua_harness.benches.tron2.agent import actions, candidates, control
from rua_harness.benches.tron2.policy_tools import parse_action


class Hand(dict):
    at = (0.45, 0.2, -0.3)
    gripper = 1


class Scene:
    def image(self, cam):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[320:331, 200:211, 2] = 255
        frame[350:361, 400:411, 0] = 255
        return frame

    def to_world(self, cam, xy):
        self.xy = xy
        return SimpleNamespace(xyz=(0.4, 0.1, -0.44))

    def state(self):
        return SimpleNamespace(left=Hand(contacts=0))


def test_candidates_ignore_hue():
    rgb = Scene().image("head")
    assert candidates(rgb) == candidates(rgb[:, :, ::-1]) == [(205, 325), (405, 355)]
    with pytest.raises(ValueError):
        candidates(rgb[:340])


def test_tools_relative_to_observed_depth():
    menu = actions((0.42, 0.12, -0.44))
    for call in menu.values():
        parse_action(json.dumps(call))
    assert menu["DESCEND"]["args"]["xyz"] == pytest.approx([0.42, 0.12, -0.445])
    assert menu["TRANSPORT"]["args"]["xyz"] == pytest.approx([0.42, 0.20, -0.34])


@pytest.mark.parametrize("action,error", [("FINISH", None), ("LIFT", RuntimeError), ("import os", ValueError)])
def test_choice_and_early_stop(tmp_path, action, error):
    rec = SimpleNamespace(dir=tmp_path)
    (tmp_path / "pictures").mkdir()
    turns = []
    robot = Scene()
    responses = iter(["right", action])

    def reply(request):
        body = json.loads(request.content)
        assert body["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
        return httpx.Response(
            200, json=dict(choices=[dict(finish_reason="stop", message=dict(content=next(responses)))])
        )

    with httpx.Client(transport=httpx.MockTransport(reply), base_url="http://localhost/v1") as client:
        args = (robot, client, "test", rec, turns, "move cube", 2, time.monotonic() + 10)
        if error:
            with pytest.raises(error):
                control(*args)
            assert "call" not in turns[-1]
        else:
            control(*args)
            assert turns[-1]["call"]["tool"] == "finish"
    assert robot.xy == (405, 355)
    assert all(json.dumps(name) in turns[-1]["grammar"] for name in actions([0] * 3))
