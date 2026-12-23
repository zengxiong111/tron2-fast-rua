"""Reconcile the recorded Linux runs with the native episode protocol, offline."""

import json
import unittest
from pathlib import Path

from fast_rua.agent_loop.episode import Episode
from fast_rua.envs.tron2.env import terminal_result

DATA = Path(__file__).resolve().parents[2] / "validation/tron2"


class RecordedEpisodes(unittest.TestCase):
    def test_measured_actions_and_negative_control(self):
        identifiers = set()
        reference = None
        for name, close in (("pilot", 1), ("close", 1), ("open", 0)):
            with self.subTest(run=name):
                report = json.loads((DATA / f"{name}-dojo.json").read_text())
                run = json.loads((DATA / f"{name}-episode.json").read_text())
                state = run["open"]["state"]
                self.assertFalse(run["open"]["done"])
                self.assertEqual(run["open"]["executed"], 0)
                self.assertEqual(set(state), {"left_rad", "right_rad", "left_sliders_m"})
                self.assertEqual(len(report["initial_objects"]), 9)
                if reference is None:
                    reference = (state, report["initial_objects"])
                self.assertEqual((state, report["initial_objects"]), reference)
                action = {"left": {"close": close, "lift": 1}}
                result = terminal_result(report, action, state)
                self.assertEqual(result, run["step"])
                self.assertNotIn(result["episode_id"], identifiers)
                identifiers.add(result["episode_id"])
                episode = Episode(env_args={}, uid=run["episode"]["uid"])
                episode.update(result)
                self.assertEqual(episode.record(), run["episode"])
                self.assertEqual(episode.chunk_rewards, [float(close)])
                self.assertEqual(episode.success, bool(close))
                self.assertEqual(episode.num_chunks, 1)
                with self.assertRaisesRegex(RuntimeError, "commands"):
                    terminal_result(report, {"left": {"close": 1 - close, "lift": 1}}, state)
