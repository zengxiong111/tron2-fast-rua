"""Check the archived RGB-D, model decisions and simulator traces without Kit or model weights."""

import json
import unittest
from hashlib import sha256
from pathlib import Path

from fast_rua.agent_loop.episode import Episode
from fast_rua.envs.tron2.env import INSTRUCTION, terminal_result
from fast_rua.envs.tron2.infer import MODEL, SYSTEM, parse_action
from fast_rua.envs.tron2.vision import EMPTY_HAND, validate

DATA = Path(__file__).resolve().parents[2] / "validation/tron2/vision"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frame_hash(folder, extension):
    return sha256((folder / f"frame-0000.{extension}").read_bytes()).hexdigest()


class VisionRecordTests(unittest.TestCase):
    def check_decision(self, record, png_hash, instruction, close):
        self.assertEqual(record["model"], MODEL)
        self.assertEqual(record["system_prompt"], SYSTEM)
        self.assertEqual(record["image_sha256"], png_hash)
        self.assertEqual(record["instruction"], instruction)
        self.assertEqual(record["status"], "accepted")
        self.assertEqual(record["finish_reason"], "stop")
        self.assertEqual(parse_action(record["raw_text"]), record["action"])
        self.assertEqual(record["action"], {"left": {"close": close, "lift": 1}})

    def test_same_image_opposite_instructions(self):
        folder = DATA / "paired"
        png = frame_hash(folder, "png")
        positive = load(folder / "positive.json")
        negative = load(folder / "negative.json")
        self.assertEqual(positive["weights_sha256"], negative["weights_sha256"])
        self.check_decision(positive, png, INSTRUCTION, 1)
        self.check_decision(negative, png, EMPTY_HAND, 0)

    def test_first_frame_through_official_pickup_reward(self):
        for name, instruction, close in (
            ("pickup", INSTRUCTION, 1),
            ("empty-hand", EMPTY_HAND, 0),
            ("guarded", INSTRUCTION, 1),
        ):
            with self.subTest(run=name):
                folder = DATA / name
                inference = load(folder / "inference.json")
                report = load(folder / "dojo.json")
                run = load(folder / "episode.json")
                initial = run["open"]
                self.assertEqual(initial["images"], ["dojo/frame-0000.png"])
                self.assertEqual(initial["executed"], 0)
                self.assertTrue(report["cameras"])
                self.assertEqual(report["frames"][0]["step"], 0)
                hashes = {ext: frame_hash(folder, ext) for ext in ("png", "npz")}
                self.assertEqual(inference["location"]["frame_sha256"], hashes["npz"])
                self.check_decision(inference["decision"], hashes["png"], instruction, close)
                midpoint = report["samples"][0]["pad_midpoint"]
                self.assertEqual(inference["pad_midpoint_m"], midpoint)
                # Live nonces are discarded after acceptance. Recheck the remaining payload offline.
                action = validate(dict(inference, nonce="replay"), "replay", hashes, midpoint, instruction)
                offset = run["step"]["decision_step"]
                self.assertGreater(offset, 0)
                step = terminal_result(report, action, initial["state"], offset=offset)
                self.assertEqual(dict(step, decision_step=offset), run["step"])
                self.assertEqual(step["actions"], [action])
                # The negative control changes the model instruction only. Both tasks score a pickup.
                self.assertEqual(step["instruction"], INSTRUCTION)
                self.assertEqual(step["rewards"], [float(close)])
                self.assertEqual(step["lift_m"] > 0.1, bool(close))
                episode = Episode(env_args={}, uid=run["episode"]["uid"])
                episode.update(step)
                self.assertEqual(episode.record(), run["episode"])
                self.assertEqual(episode.success, bool(close))
                with self.assertRaisesRegex(RuntimeError, "commands"):
                    terminal_result(report, action, initial["state"], offset=offset + 40)

    def test_guarded_lift_matches_the_trace(self):
        folder = DATA / "guarded"
        report = load(folder / "dojo.json")
        run = load(folder / "episode.json")
        offset = run["step"]["decision_step"]
        guard = report["lift_preflight"]
        self.assertEqual(guard["step"], offset + 800)
        self.assertEqual(guard["status"], "passed")
        self.assertEqual(report["motion_at_end"]["diagnostics"]["unchecked"], [])
        for patch in ({"status": "pending"}, {"step": offset + 760}, {"sliders_m": [0.0, 0.0]}):
            with self.subTest(patch=patch), self.assertRaisesRegex(RuntimeError, "preflight"):
                terminal_result(
                    dict(report, lift_preflight={**guard, **patch}),
                    run["episode"]["actions"][0],
                    run["open"]["state"],
                    offset=offset,
                )

    def test_geometry_control_preserves_the_open_hand_exception(self):
        for name in ("pickup", "guarded", "empty-hand"):
            with self.subTest(run=name):
                report = load(DATA / name / "dojo.json")
                audit = load(DATA / name / "audit.json")
                frames = audit["frames"]
                self.assertEqual([f["step"] for f in frames], [f["step"] for f in report["frames"]])
                moving = [f for f in frames if f.get("midpoint_delta_mm", 0) >= 15]
                self.assertGreaterEqual(len(moving), 2)
                failed = [f["step"] for f in moving if f["previous_depth_p50_mm"] <= 5]
                self.assertEqual(failed, audit["failed_control_steps"])
                self.assertEqual(failed, [4800, 5200, 5600, 6000] if name == "empty-hand" else [])
                self.assertEqual(audit["status"], "failed" if failed else "passed")
