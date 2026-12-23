"""Check two actual feedback cycles separately from the old, single-image task."""

import base64
import json
import os
import unittest
from hashlib import sha256
from pathlib import Path

from fast_rua.envs.tron2 import guided, multiturn

ROOT = Path(__file__).resolve().parents[2] / "validation/tron2"
DATA = ROOT / "turns"


def read(path):
    return json.loads(path.read_text())


class DecisionTests(unittest.TestCase):
    def test_vetoes_do_not_turn_into_automatic_grasps(self):
        inside = dict(relation="inside", recommended_close=1)
        outside = dict(relation="above", recommended_close=0)
        uncertain = dict(relation="ambiguous", recommended_close=None)
        self.assertEqual(guided.checked_action(1, "hold", inside), "hold")
        self.assertEqual(guided.checked_action(1, "close", outside), "hold")
        refused = guided.decide(1, uncertain, None, None, None)
        self.assertIsNone(refused["model"])
        self.assertEqual(refused["action"], "hold")
        with self.assertRaises(ValueError):
            guided.parse_choice('{"action":"lift"}', 1)
        with self.assertRaises(ValueError):
            guided.parse_choice('{"action":"lift","x":1}', 2)
        with self.assertRaises(ValueError):
            guided.parse_choice('{"action":"lift"} trailing text', 2)

    def test_finger_feedback_can_cancel_lift(self):
        first = dict(pad_midpoint=[0.4, 0.0, 0.8])
        second = dict(first, sliders_m=[0.028, 0.029])
        for command, sample, allowed in (
            ("close", second, True),
            ("hold", second, False),
            ("close", dict(second, sliders_m=[0.04, 0.04]), False),
            ("close", dict(second, sliders_m=[0.024, 0.034]), False),
            ("close", dict(second, sliders_m=[0, 0]), False),
            ("close", dict(second, pad_midpoint=[0.39, 0, 0.8]), False),
        ):
            evidence = guided.feedback(command, first, sample)
            self.assertEqual(guided.checked_action(2, "lift", evidence), "lift" if allowed else "abort")
            self.assertEqual(guided.checked_action(2, "abort", evidence), "abort")
        with self.assertRaises(ValueError):
            guided.feedback("close", first, dict(second, sliders_m=[0.029, float("nan")]))

    def test_wrong_frame_rejected_before_model_call(self):
        p = dict(type="observation", turn=2, nonce="b", episode_id=1, step=800, physics_step=900)
        prior = dict(nonce="a", episode_id=1, physics_step=100)
        for changes in (dict(nonce="a"), dict(episode_id=2), dict(physics_step=100), dict(step=0)):
            with self.assertRaises(ValueError):
                guided.observe({**p, **changes}, 2, prior)
        with self.assertRaisesRegex(ValueError, "digest"):
            guided.observe(dict(p, hashes={}, png="YQ==", npz="YQ=="), 2, prior)

    def test_same_pose_pair_before_and_after_clarifying_description(self):
        scene = ROOT / "vision/empty-hand"
        for step, action in ((0, "close"), (7600, "hold")):
            for version in ("probe-v1", "probe-v2"):
                name = f"frame-{step:04d}"
                row = read(DATA / version / f"{name}.json")
                self.assertEqual(row["image_sha256"], sha256((scene / f"{name}.png").read_bytes()).hexdigest())
                self.assertEqual(row["frame_sha256"], sha256((scene / f"{name}.npz").read_bytes()).hexdigest())
                self.assertEqual(row["action"], action)
                proposed = guided.parse_choice(row["raw_text"], 1)
                self.assertEqual(row["proposal"], proposed)
                self.assertEqual(row["vetoed"], version == "probe-v1" and step == 7600)
                self.assertEqual(guided.checked_action(1, proposed, row["geometry"]), action)
                if version == "probe-v2":
                    self.assertEqual(row["instruction"], guided.prompt(1, row["geometry"]))

    def test_boundary_is_never_sent_to_the_model(self):
        for step, relation, action in (
            (4000, "inside", "close"),
            (4400, "ambiguous", "hold"),
            (4800, "above", "hold"),
        ):
            row = read(DATA / "intermediate" / f"frame-{step}.json")
            self.assertEqual(row["geometry"]["relation"], relation)
            self.assertEqual(row["action"], action)
            if relation == "ambiguous":
                self.assertIsNone(row["model"])
            else:
                self.assertEqual(guided.parse_choice(row["raw_text"], 1), action)

    def test_two_model_calls_share_one_real_episode(self):
        for name in ("trial", "guarded"):
            folder = DATA / name
            result = read(folder / "episode.json")
            episode = result["episode"]
            report = read(folder / "dojo.json")
            turns = result["turns"]
            self.assertEqual(multiturn.finish(report, turns, uid=episode["uid"]), result)
            self.assertEqual(episode["num_chunks"], 2)
            self.assertEqual(episode["chunk_rewards"], [0.0, 1.0])
            self.assertEqual(turns[0]["hashes"]["npz"], read(folder / "location.json")["frame_sha256"])
            self.assertNotEqual(turns[0]["hashes"]["png"], turns[1]["hashes"]["png"])
            self.assertEqual(read(folder / "audit.json")["status"], "passed")
            for i, turn in enumerate(turns, 1):
                info = turn["evidence"]
                self.assertEqual(info["turn"], i)
                self.assertEqual(info["step"], turn["step"])
                self.assertEqual(info["episode_id"], report["episode"]["initial"]["episode_id"])
                self.assertEqual(info["hashes"], turn["hashes"])
                self.assertEqual(info["image_sha256"], turn["hashes"]["png"])
                self.assertEqual(info["proposal"], guided.parse_choice(info["raw_text"], i))
                self.assertEqual(info["instruction"], guided.prompt(i, info["geometry"]))
                self.assertEqual(guided.checked_action(i, info["proposal"], info["geometry"]), turn["action"])
                if name == "guarded":
                    for ext in ("png", "npz"):
                        data = (folder / f"turn-{i}.{ext}").read_bytes()
                        self.assertEqual(sha256(data).hexdigest(), turn["hashes"][ext])
            self.assertEqual(
                guided.feedback(turns[0]["action"], turns[0]["sample"], turns[1]["sample"]),
                turns[1]["evidence"]["geometry"],
            )

    @unittest.skipUnless(os.environ.get("TRON2_RUNTIME"), "requires TRON2 forks, MuJoCo and the prepared robot")
    def test_replay_both_observations_and_direct_kinematics(self):
        from tron2_robodojo.spatial import classify

        folder = DATA / "guarded"
        turns = read(folder / "episode.json")["turns"]
        first = None
        for i, turn in enumerate(turns, 1):
            files = {ext: (folder / f"turn-{i}.{ext}").read_bytes() for ext in ("png", "npz")}
            packet = dict(turn, type="observation", nonce=f"replay-{i}")
            packet.update({k: base64.b64encode(v).decode() for k, v in files.items()})
            self.assertEqual(guided.observe(packet, i, first), files)
            if i == 1:
                first = packet
        fk = guided.make_geometry()
        verdict = classify(read(folder / "location.json"), first["sample"], fk)
        self.assertEqual(verdict["relation"], "inside")
        for x, y in zip(verdict["clearance_m"], first["evidence"]["geometry"]["clearance_m"], strict=True):
            self.assertAlmostEqual(x, y, places=6)
