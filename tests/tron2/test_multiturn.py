"""Offline two-turn host tests. No Kit, model weights or GPU required."""

import base64
import json
import os
import unittest
from hashlib import sha256
from importlib.util import find_spec
from multiprocessing import Pipe
from pathlib import Path

from fast_rua.envs.tron2 import multiturn as mt
from fast_rua.envs.tron2.env import InvalidAction

DATA = Path(__file__).resolve().parents[2] / "validation/tron2/vision/guarded"


def sample(step):
    return dict(
        step=step, q=[0.1] * 7, sliders_m=[0.028] * 2 if step >= 800 else [0, 0], pad_midpoint=[0.39, -0.04, 0.79]
    )


def example(lift=True):
    """Synthetic trace with real callback timing. No use of model or validation data."""
    n = 65 if lift else 200
    samples = [dict(sample(step), action={"gripper": "hold", "arm": "hold"}) for step in range(0, n * 40, 40)]
    samples[3]["action"]["gripper"] = "close"
    if lift:
        samples[25]["action"]["arm"] = "lift"
    frames = [dict(step=step, physics_step=100 + step) for step in range(0, n * 40, 400)]
    report = dict(
        integration="passed",
        policy="external",
        mode="pickup",
        task="general_pickup",
        robot="DACH_TRON2A",
        cameras=True,
        dt_s=0.001,
        reset_host_step=100,
        samples=samples,
        frames=frames,
        motion_at_end=None,
        pickup_passed=lift,
        other_rise_m=0.001,
        episode=dict(
            initial=dict(episode_id=11, step_id=0, command_seq=123),
            final=dict(episode_id=11, step_id=n * 40, command_seq=987),
            actions=n,
            physics_steps=n * 40,
            done=True,
            truncated=False,
            reward=float(lift),
            lift_m=0.101 if lift else 0.0,
            success=lift,
        ),
    )
    if lift:
        report["lift_preflight"] = dict(status="passed", step=1000, sliders_m=[0.028] * 2)
        report["motion_at_end"] = dict(
            episode_id=11,
            operation="servo_j",
            target_group=0,
            published_frames=4,
            diagnostics=dict(unchecked=[]),
            status="reset",
            reason="episode_ended",
        )
    return report, [
        dict(turn=1, step=0, decision_step=120, physics_step=100, episode_id=11, sample=sample(0), action="close"),
        dict(
            turn=2,
            step=800,
            decision_step=1000,
            physics_step=900,
            episode_id=11,
            sample=sample(800),
            action="lift" if lift else "abort",
        ),
    ]


class MultiturnTests(unittest.TestCase):
    def test_nonblocking_second_observation_after_closure(self):
        parent, child = Pipe()
        with parent, child:
            policy = mt.TurnPolicy(child)
            for step in range(0, 2600, 40):
                if step == 240:
                    parent.send((1, "close"))
                if step == 1640:
                    parent.send((2, "lift"))
                action = policy(sample(step))
                self.assertEqual(action, {240: {"gripper": "close"}, 1640: {"arm": "lift"}}.get(step, {}))
                if step in (0, 1200):
                    self.assertEqual(mt.event(parent, "observation", 1 if step == 0 else 2, 1), sample(step))
                if step in (240, 1640):
                    self.assertEqual(mt.event(parent, "accepted", 1 if step == 240 else 2, 1), step)
            self.assertFalse(parent.poll(0))
            with self.assertRaisesRegex(RuntimeError, "missed"):
                policy(sample(2640))

    def test_neither_turn_has_an_automatic_action(self):
        for turn in (1, 2):
            parent, child = Pipe()
            with self.subTest(turn=turn), parent, child:
                policy = mt.TurnPolicy(child)
                if turn == 2:
                    parent.send((1, "hold"))
                for step in range(0, mt.DEADLINES[turn - 1], 40):
                    action = policy(sample(step))
                    self.assertNotIn("arm", action)
                with self.assertRaisesRegex(TimeoutError, f"turn {turn}"):
                    policy(sample(mt.DEADLINES[turn - 1]))

    def test_duplicate_or_out_of_order_decision(self):
        parent, child = Pipe()
        with parent, child:
            policy = mt.TurnPolicy(child)
            parent.send((1, "close"))
            parent.send((1, "close"))
            for step in range(0, 800, 40):
                policy(sample(step))
            with self.assertRaisesRegex(ValueError, "stale"):
                policy(sample(800))
        for turn, action in ((1, "lift"), (2, "close"), (False, "hold"), (3, "abort")):
            with self.subTest(turn=turn, action=action), self.assertRaises(ValueError):
                mt.command(turn, action)

    def test_response_framing_and_partial_line_timeout(self):
        parent, child = Pipe()
        with parent, child:
            read, write = os.pipe()
            with os.fdopen(read, "rb") as stream, os.fdopen(write, "wb", buffering=0) as writer:
                writer.write(b'{"action":"close"}' + b"\n")
                self.assertEqual(mt.receive_reply(stream, parent, 1), dict(action="close"))
                writer.write(b'{"a":1,"a":2}\n')
                with self.assertRaises(InvalidAction):
                    mt.receive_reply(stream, parent, 1)
                writer.write(b"{}\n{}\n")
                with self.assertRaisesRegex(ValueError, "one response"):
                    mt.receive_reply(stream, parent, 1)
                writer.write(b"{")
                with self.assertRaises(TimeoutError):
                    mt.receive_reply(stream, parent, 0.02)
                child.close()
                with self.assertRaisesRegex(RuntimeError, "Kit stopped"):
                    mt.receive_reply(stream, parent, 1)

    def test_binding_and_optional_evidence(self):
        reply = dict(nonce="once", turn=1, hashes=dict(png="a", npz="b"), action="close")
        packet = dict(reply, episode_id=4, step=0)
        self.assertEqual(mt.validate_reply(packet, reply), "close")
        for change in (
            dict(turn=2),
            dict(turn=True),
            dict(nonce="stale"),
            dict(hashes={}),
            dict(action="lift"),
            dict(evidence=dict(episode_id=8)),
            dict(evidence=dict(action="hold")),
            dict(extra=None),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                mt.validate_reply(packet, dict(reply, **change))

    @unittest.skipUnless(find_spec("numpy") and find_spec("PIL"), "requires NumPy and Pillow")
    def test_packaging_from_real_reset_capture(self):
        import numpy as np

        trace = json.loads((DATA / "dojo.json").read_text())
        with np.load(DATA / "frame-0000.npz", allow_pickle=False) as frame:
            obs = dict(step=0, q=frame["q"][:14].tolist(), sliders_m=trace["samples"][0]["sliders_m"])
        packet = mt.observation(DATA, 1, obs)
        self.assertEqual(packet["episode_id"], trace["episode"]["initial"]["episode_id"])
        self.assertEqual(packet["sample"]["pad_midpoint"], trace["samples"][0]["pad_midpoint"])
        self.assertNotIn("scissors_xyz", packet["sample"])
        for ext in ("png", "npz"):
            self.assertEqual(sha256(base64.b64decode(packet[ext])).hexdigest(), packet["hashes"][ext])
        obs["q"][0] += 0.1
        with self.assertRaisesRegex(ValueError, "disagree"):
            mt.observation(DATA, 1, obs)

    def test_official_outcome_and_abort(self):
        for lift in (True, False):
            report, turns = example(lift)
            result = mt.finish(report, turns, uid="fixed")
            self.assertEqual(result["episode"]["uid"], "fixed")
            self.assertEqual(result["episode"]["actions"], [{"gripper": "close"}, {"arm": "lift" if lift else "hold"}])
            self.assertEqual(result["episode"]["num_chunks"], 2)
            self.assertEqual(result["episode"]["chunk_rewards"], [0.0, float(lift)])
            self.assertEqual(result["episode"]["success"], lift)
            self.assertEqual(result["step"]["pickup_passed"], lift)
            self.assertEqual(result["step"]["motion_status"], "reset" if lift else None)

    def test_tampered_observation_timing_and_scoring(self):
        for modify in (
            lambda r, t: t[1].update(episode_id=12),
            lambda r, t: t[1].update(decision_step=960),
            lambda r, t: t[1].update(step=400),
            lambda r, t: t[1]["sample"].update(sliders_m=[0.0, 0.0]),
            lambda r, t: r["episode"].update(lift_m=0.1),
            lambda r, t: r["lift_preflight"].update(step=960),
            lambda r, t: r["samples"][0]["action"].update(gripper="close"),
        ):
            report, turns = example()
            modify(report, turns)
            with self.assertRaises(RuntimeError):
                mt.finish(report, turns)

    def test_stale_grasp_blocks_lift_and_replay(self):
        for key, index, value in (
            ("q", 6, 0.111),
            ("q", 0, float("nan")),
            ("sliders_m", 1, 0.024),
            ("sliders_m", 0, float("inf")),
        ):
            with self.subTest(key=key, value=value):
                parent, child = Pipe()
                with parent, child:
                    policy = mt.TurnPolicy(child)
                    parent.send((1, "close"))
                    for step in range(0, 1000, 40):
                        policy(sample(step))
                    parent.send((2, "lift"))
                    late = sample(1000)
                    late[key][index] = value
                    with self.assertRaisesRegex(RuntimeError, "drift"):
                        policy(late)
                report, turns = example()
                report["samples"][25][key][index] = value
                with self.assertRaisesRegex(RuntimeError, "drift"):
                    mt.finish(report, turns)

    def test_grasp_check_allows_small_drift_and_empty_hand_control(self):
        report, turns = example()
        report["samples"][25]["q"][1] += 0.009
        report["samples"][25]["sliders_m"][1] -= 0.00299
        report["lift_preflight"]["sliders_m"] = report["samples"][25]["sliders_m"].copy()
        self.assertTrue(mt.finish(report, turns)["episode"]["success"])
        report, turns = example()
        turns[0]["action"] = report["samples"][3]["action"]["gripper"] = "hold"
        for s in report["samples"]:
            s["sliders_m"] = [0.0, 0.0]
        turns[1]["sample"]["sliders_m"] = [0.0, 0.0]
        report["lift_preflight"]["sliders_m"] = [0.0, 0.0]
        report["episode"].update(reward=0.0, lift_m=0.0, success=False)
        report["pickup_passed"] = False
        result = mt.finish(report, turns)
        self.assertEqual(result["episode"]["actions"], [{"gripper": "hold"}, {"arm": "lift"}])
        self.assertFalse(result["episode"]["success"])
