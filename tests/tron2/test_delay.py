"""Exercise the delay measurements offline. No real-time sleeps or model calls."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fast_rua.envs.tron2 import delay

DATA = Path(__file__).resolve().parents[2] / "validation/tron2/vision"


def load(name="pickup"):
    return tuple(json.loads((DATA / name / file).read_text()) for file in ("episode.json", "dojo.json"))


class DelayTests(unittest.TestCase):
    def test_wait_boundaries_and_early_task_termination(self):
        run, report = load()
        result = delay.summarize(run, report, 5, 5.002)
        offset = result["decision_step"]
        self.assertEqual(result["start_step"], 0)
        self.assertEqual(result["wait_samples"], offset // 40 + 1)
        self.assertEqual(result["wait_sim_s"], offset * 0.001)
        self.assertEqual(result["close_step"], offset + 160)
        self.assertEqual(result["lift_step"], offset + 800)
        self.assertEqual(result["motion_status"], "reset")
        self.assertEqual(result["reward"], 1.0)
        self.assertTrue(result["pickup_passed"])

    def test_peak_and_end_drift_only_use_wait_samples(self):
        run, report = load()
        first, second = report["samples"][:2]
        end_index = run["step"]["decision_step"] // 40
        second["pad_midpoint"][0] += 0.003
        second["pad_midpoint"][1] += 0.004
        second["q"][1:3] = [x + 0.002 for x in first["q"][1:3]]
        report["samples"][end_index]["sliders_m"] = [0.0001, 0.0002]
        report["samples"][end_index + 1]["sliders_m"] = [0.003, 0.003]
        result = delay.summarize(run, report, 0.5, 0.501)
        self.assertAlmostEqual(result["pad_midpoint_m"]["peak_drift"], 0.005, places=5)
        self.assertLess(result["pad_midpoint_m"]["end_drift"], 0.001)
        self.assertAlmostEqual(result["left_arm_rad"]["peak_drift"], 0.002)
        self.assertEqual(result["sliders_m"]["peak_drift"], 0.0002)
        self.assertEqual(result["sliders_m"]["end_drift"], 0.0002)

    def test_reject_frozen_wrong_or_invalid_measurements(self):
        run, report = load()
        for seconds, elapsed in ((0.5, 0.49), (15.0, float("nan")), (2.0, 2.0)):
            with self.assertRaises(ValueError):
                delay.summarize(run, report, seconds, elapsed)
        report["samples"][1]["scissors_xyz"][1] = float("inf")
        with self.assertRaises(ValueError):
            delay.summarize(run, report, 0.5, 0.51)
        run["step"]["decision_step"] = 0
        with self.assertRaisesRegex(ValueError, "physics progress"):
            delay.summarize(run, report, 0.5, 0.51)
        with self.assertRaisesRegex(RuntimeError, "commands"):
            delay.summarize(*load("empty-hand"), 5.0, 5.01)

    def test_cli_receives_frame_then_delays_before_dispatch(self):
        run, report = load()

        def rollout(out, action, choose):
            self.assertIsNone(action)
            (out / "dojo").mkdir(parents=True)
            (out / "dojo/result.json").write_text(json.dumps(report))
            self.assertEqual(choose(run["open"], out / "dojo"), {"left": {"close": 1, "lift": 1}})
            return run

        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "trial"
            with (
                patch("sys.argv", ["delay", "--seconds", "15", "--out", str(out)]),
                patch.object(delay, "rollout", rollout),
                patch.object(delay.time, "sleep") as sleep,
                patch.object(delay.time, "monotonic", side_effect=[20.0, 35.01]),
                patch("builtins.print"),
            ):
                delay.main()
            sleep.assert_called_once_with(15.0)
            result = json.loads((out / "delay.json").read_text())
            self.assertAlmostEqual(result["elapsed_s"], 15.01)
            self.assertEqual(result["requested_s"], 15.0)


class DelayRecordTests(unittest.TestCase):
    def test_recorded_waits_share_one_initial_state(self):
        reference = None
        ids = set()
        for name, seconds in (("wait05", 0.5), ("wait5", 5.0), ("wait15", 15.0)):
            with self.subTest(seconds=seconds):
                directory = DATA.parent / "delays" / name
                run, report, summary, audit = (
                    json.loads((directory / filename).read_text())
                    for filename in ("episode.json", "dojo.json", "delay.json", "audit.json")
                )
                initial = report["episode"]["initial"]
                self.assertNotIn(initial["episode_id"], ids)
                ids.add(initial["episode_id"])
                self.assertEqual(len(report["initial_objects"]), 9)
                state = (
                    report["layout_sha256"],
                    report["initial_objects"],
                    report["base_xyz"],
                    report["base_wxyz"],
                    initial["q"],
                    initial["dq"],
                    report["samples"][0]["sliders_m"],
                )
                if reference is None:
                    reference = state
                self.assertEqual(reference, state)
                computed = delay.summarize(run, report, seconds, summary["elapsed_s"])
                for key, value in computed.items():
                    if isinstance(value, dict):
                        for field in ("start", "end"):
                            self.assertEqual(value[field], summary[key][field])
                        for field in ("end_drift", "peak_drift"):
                            self.assertAlmostEqual(value[field], summary[key][field], places=14)
                    else:
                        self.assertEqual(value, summary[key])
                self.assertEqual(summary["reward"], 1.0)
                self.assertTrue(summary["pickup_passed"])
                self.assertEqual(report["lift_preflight"]["status"], "passed")
                self.assertEqual([f["step"] for f in audit["frames"]], [f["step"] for f in report["frames"]])
                self.assertEqual(audit["status"], "passed")
