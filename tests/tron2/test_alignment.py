"""Use saved RGB-D exposures. No model or active simulator is needed."""

import json
import os
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from fast_rua.envs.tron2.alignment import replay
from fast_rua.envs.tron2.vision import check_location

DATA = Path(__file__).resolve().parents[2] / "validation/tron2"
ARCHIVE = DATA / "turns/guarded"


@unittest.skipUnless(find_spec("tron2_sim"), "requires TRON2-Mani-Sim")
class AlignmentTests(unittest.TestCase):
    def test_pixel_origin_and_depth_for_both_camera_experiments(self):
        import numpy as np

        for folder, image, location in (
            (ARCHIVE, "turn-1.npz", json.loads((ARCHIVE / "location.json").read_text())),
            (
                DATA / "vision/guarded",
                "frame-0000.npz",
                json.loads((DATA / "vision/guarded/inference.json").read_text())["location"],
            ),
            (
                DATA / "vision/empty-hand",
                "frame-7600.npz",
                json.loads((DATA / "vision/pose-probe/raised-location.json").read_text()),
            ),
        ):
            with self.subTest(image=image), np.load(folder / image, allow_pickle=False) as frame:
                camera = check_location(frame, location)
                np.testing.assert_allclose(camera.K[:2, 2], [479.5, 319.5])
                np.testing.assert_allclose(camera.to_pixel(location["point_world_m"]), location["pixel_xy"])
                for bad in (
                    dict(step=-1),
                    dict(pixel_xy=[-1, 1]),
                    dict(optical_depth_m=1.5),
                    dict(point_world_m=[0, 0, 0]),
                ):
                    with self.assertRaises(ValueError):
                        check_location(frame, {**location, **bad})

    @unittest.skipUnless(os.environ.get("TRON2_RUNTIME"), "requires the DACH model and RoboDojo fixture")
    def test_measured_reset_and_followup(self):
        import numpy as np

        result = replay(ARCHIVE)
        self.assertEqual((result["frame"], result["camera"]), ("base_Link", "external"))
        np.testing.assert_allclose(result["target_m"], [0.162542, 0.525443, -0.436640], atol=1e-6)
        np.testing.assert_allclose(result["reset"]["tron2"]["delta_wrist_m"], [-0.0021, 0, -0.1163], atol=1e-6)
        np.testing.assert_allclose(result["reset"]["v1"]["delta_wrist_m"], [-0.0021, 0, -0.1283], atol=1e-6)
        first, second = result["turns"]
        self.assertEqual(first["left_grip"]["opening"], 1)
        self.assertIsNone(first["left_grip"]["requested_opening"])
        self.assertEqual(second["left_grip"]["requested_opening"], 0)
        self.assertAlmostEqual(second["left_grip"]["width_m"], 0.02266267)
        self.assertIsNone(second["left_grip"]["holding"])

        report = json.loads((ARCHIVE / "dojo.json").read_text())
        report["base_xyz"][0] += 0.01
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "dojo.json"
            bad.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "base pose"):
                replay(ARCHIVE, bad)
