"""Replay the fixed-instruction counterexample and independently check gripper geometry."""

import json
import os
import unittest
from hashlib import sha256
from pathlib import Path

from fast_rua.envs.tron2.infer import MODEL, SYSTEM, parse_action
from fast_rua.envs.tron2.vision import in_pickup_area

DATA = Path(__file__).resolve().parents[2] / "validation/tron2/vision"
SCENE = DATA / "empty-hand"
PROBE = DATA / "pose-probe"


def read(path):
    return json.loads(path.read_text())


def pairs():
    samples = read(SCENE / "dojo.json")["samples"]
    yield read(PROBE / "start.json"), read(SCENE / "inference.json")["location"], samples[0], True
    raised = next(s for s in samples if s["step"] == 7600)
    yield read(PROBE / "raised.json"), read(PROBE / "raised-location.json"), raised, False


class PoseProbeTests(unittest.TestCase):
    def test_archived_answers_disagree_with_the_two_gripper_positions(self):
        first = read(PROBE / "start.json")
        for decision, location, sample, aligned in pairs():
            with self.subTest(step=sample["step"]):
                self.assertEqual(decision["instruction"], first["instruction"])
                self.assertEqual(decision["model"], MODEL)
                self.assertEqual(decision["system_prompt"], SYSTEM)
                self.assertEqual(decision["weights_sha256"], first["weights_sha256"])
                self.assertEqual(decision["finish_reason"], "stop")
                self.assertEqual(location["step"], sample["step"])
                self.assertEqual(location["instances"], 1)
                for ext, digest in (("png", decision["image_sha256"]), ("npz", location["frame_sha256"])):
                    frame = SCENE / f"frame-{sample['step']:04d}.{ext}"
                    self.assertEqual(sha256(frame.read_bytes()).hexdigest(), digest)
                self.assertEqual(in_pickup_area(location["point_world_m"], sample["pad_midpoint"]), aligned)
                action = parse_action(decision["raw_text"])
                self.assertEqual(action, decision["action"])
                # These are historical errors, not desired behavior of a future model.
                self.assertNotEqual(bool(action["left"]["close"]), aligned)

    @unittest.skipUnless(os.environ.get("TRON2_RUNTIME"), "requires DACH, MuJoCo and the TRON2 RoboDojo fork")
    def test_surface_point_in_the_actual_finger_gap(self):
        import numpy as np
        from tron2_robodojo.check_rgbd import make_fk
        from tron2_sim.backends import MODEL_XML

        fk = make_fk(Path(os.environ["TRON2_RUNTIME"]) / MODEL_XML["dach"].relative_to("runtime"))
        for _, location, sample, aligned in pairs():
            with self.subTest(step=sample["step"]):
                _, (a, rotation, half), (b, other_rotation, other_half) = fk(sample["q"], sample["sliders_m"])
                np.testing.assert_allclose(rotation, other_rotation, atol=1e-7)
                np.testing.assert_allclose(half, other_half)
                span = (b - a) @ rotation
                np.testing.assert_allclose(span[1:], 0, atol=1e-7)
                local = (location["point_world_m"] - (a + b) / 2) @ rotation
                bounds = [abs(span[0]) / 2 - half[0], half[1], half[2]]
                self.assertEqual(bool(np.all(np.abs(local) <= bounds)), aligned)
