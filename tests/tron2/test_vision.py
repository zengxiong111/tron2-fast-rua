"""No images, simulator, model, or network are needed for these contract tests."""

import copy
import json
import unittest
from multiprocessing import Pipe

from fast_rua.envs.tron2.env import INSTRUCTION
from fast_rua.envs.tron2.infer import MODEL
from fast_rua.envs.tron2.vision import validate
from fast_rua.envs.tron2.worker import PickupPolicy

ACTION = {"left": {"close": 1, "lift": 1}}
HASHES = {"png": "a" * 64, "npz": "b" * 64}
OBS = {"q": [0.0] * 14, "sliders_m": (0.0, 0.0)}
PAD = (0.4, -0.04, 0.8)


def response():
    return {
        "nonce": "current",
        "decision": dict(
            model=MODEL,
            image_sha256=HASHES["png"],
            instruction=INSTRUCTION,
            status="accepted",
            raw_text=json.dumps(ACTION),
            finish_reason="stop",
            action=copy.deepcopy(ACTION),
        ),
        "location": dict(
            method="sam3",
            prompt="scissors",
            score=0.8,
            status="located",
            instances=1,
            step=0,
            frame_sha256=HASHES["npz"],
            point_world_m=[0.39, -0.04, 0.78],
        ),
    }


class VisionTests(unittest.TestCase):
    def test_binding_and_grasp_area(self):
        self.assertEqual(validate(response(), "current", HASHES, PAD), ACTION)
        with self.assertRaises(ValueError):
            validate(response(), "other", HASHES, PAD)
        for part, key, value in (
            ("decision", "image_sha256", "other"),
            ("decision", "action", {"left": {"close": 0, "lift": 1}}),
            ("decision", "instruction", "else"),
            ("decision", "status", "rejected"),
            ("location", "step", 1),
            ("location", "score", 0.12),
            ("location", "frame_sha256", "other"),
            ("location", "method", "mint"),
            ("location", "instances", 2),
            ("location", "status", "no_detection"),
            ("location", "point_world_m", [0.4, -0.04, 0.60]),
            ("location", "point_world_m", [0.45, -0.04, 0.78]),
            ("location", "point_world_m", [float("nan"), -0.04, 0.78]),
        ):
            with self.subTest(key=key, value=value):
                reply = response()
                reply[part][key] = value
                with self.assertRaises(ValueError):
                    validate(reply, "current", HASHES, PAD)

    def test_control_waits_without_pausing_feedback(self):
        parent, child = Pipe()
        with parent, child:
            policy = PickupPolicy(child, live=True)
            for k in range(0, 1200, 40):
                self.assertEqual(policy(dict(OBS, step=k)), {})
            self.assertEqual(parent.recv(), (OBS["q"], OBS["sliders_m"]))
            parent.send(True)
            self.assertEqual(policy(dict(OBS, step=1200)), {})
            self.assertEqual(parent.recv(), 1200)
            for k in range(1240, 2040, 40):
                result = policy(dict(OBS, step=k))
                expected = {1360: {"gripper": "close"}, 2000: {"arm": "lift"}}.get(k, {})
                self.assertEqual(result, expected)

    def test_missing_action_cannot_auto_grasp(self):
        parent, child = Pipe()
        with parent, child:
            policy = PickupPolicy(child, live=True)
            for k in range(0, 4800, 40):
                self.assertEqual(policy(dict(OBS, step=k)), {})
            with self.assertRaises(TimeoutError):
                policy(dict(OBS, step=4800))
