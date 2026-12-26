"""Exercise the Python pickup contract without installing either simulation repo."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fast_rua.envs.tron2 import multiturn, worker
from fast_rua.envs.tron2.env import Tron2Env
from fast_rua.envs.tron2.preflight import check_pickup


def modules(pickup):
    sim = SimpleNamespace(
        __file__="sim.py",
        IsaacLabAdapter=object,
        HostTiming=lambda mode: SimpleNamespace(dt=0.001, observation_hz=25),
        WristLimit=object,
        MuJoCoCollisionCheck=object,
        PathValidator=object,
    )
    return {
        "tron2_sim": sim,
        "tron2_robodojo.robodojo_scissors": SimpleNamespace(),
        "tron2_robodojo.verify_robodojo": SimpleNamespace(__file__="dojo.py", run_pickup=pickup),
    }


class PreflightTests(unittest.TestCase):
    def test_missing_and_incompatible_sim(self):
        for sim in (None, SimpleNamespace(__file__="main.py", __version__="0.2.0")):
            with self.subTest(sim=sim), patch.dict(sys.modules, {"tron2_sim": sim}):
                with self.assertRaisesRegex(RuntimeError, "codex/embedded-control-runtime") as error:
                    check_pickup(vision=True)
                if sim:
                    self.assertIn("IsaacLabAdapter", str(error.exception))

    def test_reject_wrong_timing_and_missing_dojo(self):
        deps = modules(None)
        deps["tron2_robodojo.robodojo_scissors"] = None
        with patch.dict(sys.modules, deps):
            with self.assertRaisesRegex(RuntimeError, "tron2-robodojo"):
                check_pickup(vision=True)
            deps["tron2_sim"].HostTiming = lambda mode: SimpleNamespace(dt=0.001, observation_hz=50)
            with self.assertRaisesRegex(RuntimeError, "25 Hz"):
                check_pickup(vision=True)

    def test_check_never_calls_launcher_and_accepts_original_nonvisual_signature(self):
        def original(policy, *, out, robodojo, xml):
            self.fail("called launcher")

        with patch.dict(sys.modules, modules(original)):
            self.assertEqual(check_pickup(vision=False), ("sim.py", "dojo.py"))
            with self.assertRaisesRegex(RuntimeError, "rgbd"):
                check_pickup(vision=True)
        launch = Mock()
        with patch.dict(sys.modules, modules(launch)):
            self.assertEqual(check_pickup(vision=True), ("sim.py", "dojo.py"))
            launch.assert_not_called()

    def test_worker_requests_rgbd_only_for_visual_pickup(self):
        for vision in (False, True):
            launch = Mock()
            argv = ["worker", "--fd", "7", "--out", "result"] + (["--vision"] if vision else [])
            with (
                self.subTest(vision=vision),
                patch.dict(sys.modules, modules(launch)),
                patch.object(sys, "argv", argv),
                patch.object(worker, "Connection"),
            ):
                worker.main()
                self.assertEqual(launch.call_args.kwargs.get("rgbd"), True if vision else None)

    def test_both_launch_paths_fail_before_spawning_kit(self):
        with (
            TemporaryDirectory() as root,
            patch.dict(sys.modules, {"tron2_sim": None}),
            patch("subprocess.Popen") as popen,
        ):
            with self.assertRaisesRegex(RuntimeError, "tron2-mani-sim"):
                Tron2Env(out=Path(root) / "single").open()
            with self.assertRaisesRegex(RuntimeError, "tron2-mani-sim"):
                multiturn.run(Path(root) / "two")
            popen.assert_not_called()
