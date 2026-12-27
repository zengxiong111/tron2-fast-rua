"""TRON2 camera API and offline OEM rendering. No guest or hardware."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rua_harness.benches.tron2.proxy import Robot
from rua_harness.benches.tron2.session import Tron2Session
from rua_harness.benches.tron2.vision import ObservationHost
from rua_harness.kernel.host import CallFailed
from rua_harness.runtime.episode import Settings
from rua_harness.runtime.records import Records


def test_rectified_views_check_each_pixel_against_its_own_sensor():
    def sensor(h, w):
        return SimpleNamespace(
            rgb=np.zeros((h, w, 3), np.uint8),
            depth_m=np.full((h, w), 0.5),
            K=np.array([[45, 0, 15], [0, 60, 12], [0, 0, 1]]),
            T_world_camera=np.eye(4),
            capture_time_s=0.0,
        )

    frames = dict(head=sensor(48, 64), left_wrist=sensor(24, 32), right_wrist=sensor(36, 48))
    session = Tron2Session(SimpleNamespace(step=0, step_limit=100, frames=lambda: frames), "inspect")
    session.host = ObservationHost(session, Settings(), None, None)
    robot = Robot(session.dispatch)
    assert robot.camera("left_wrist").height == 24
    point = robot.to_world("head", (33, 24)).xyz
    np.testing.assert_allclose(point, [0.2, 0.1, 0.5])
    assert robot.to_pixel(point, "right_wrist") == (33, 24)
    with pytest.raises(CallFailed, match="outside left_wrist"):
        robot.to_world("left_wrist", (33, 24), z=0.5)
    with pytest.raises(CallFailed, match="outside right_wrist"):
        robot.to_world("head", (33, 24), pair=("right_wrist", (48, 0)))
    with pytest.raises(CallFailed, match="mutually exclusive"):
        robot.to_world("head", (33, 24), z=0.5, pair=("left_wrist", (0, 0)))


@pytest.mark.parametrize("scene", ["nominal", "configured", "cabinet"])
def test_oem_camera_records_and_projection(scene, monkeypatch, tmp_path):
    root = Path(os.environ.get("TRON2_OEM_ROOT", "../tron2-sim/runtime/build/oem/DACH_TRON2A")).resolve()
    if not (root / "mujoco_meshes.json").is_file():
        pytest.skip("needs OEM meshes")
    if sys.platform == "linux" and not (os.getenv("DISPLAY") or os.getenv("MUJOCO_GL") in ("egl", "osmesa")):
        pytest.skip("needs a MuJoCo offscreen renderer")
    from tron2_sim.oem_camera import camera_pose_cv

    from rua_harness.benches.tron2.backend import Backend
    from rua_harness.benches.tron2.camera_options import camera_selection

    bundle = os.getenv("TRON2_CAMERA_BUNDLE")
    if bundle and bundle != "nominal":
        monkeypatch.setenv("TRON2_CAMERA_BUNDLE", str(Path(bundle).expanduser().resolve()))
    xml = Path(os.environ.get("DAM_XML", root.parents[1] / "DAM_TRON2A/xml/robot.xml")).resolve()
    monkeypatch.chdir(tmp_path)
    if scene == "cabinet":
        from tron2_sim.cabinet import Cabinet
        from tron2_sim.oem_dynamics import build_oem_scene

        if not xml.is_file():
            pytest.skip("needs DAM XML")
        adapter, _ = build_oem_scene(root, dam_xml=xml, cabinet=Cabinet())
        # Exercise the same model and separate render process as DynamicBackend, without QEMU.
        backend = Backend.__new__(Backend)
        backend._initialize(adapter.model, 100)
        backend._rig = backend._camera_rig(adapter.model, process=True)
    else:
        with camera_selection("nominal" if scene == "nominal" else None):
            backend = Backend(root)
    session = Tron2Session(backend, "inspect")
    rec = Records(tmp_path, session.info)
    try:
        session.open(Settings(), rec, None)
        robot = Robot(session.dispatch)
        profile = json.loads((rec.dir / "camera_profile.json").read_text())
        assert "robot_accid" not in str(profile)
        if scene == "nominal" or bundle == "nominal":
            assert profile["source"] == "simulation_defaults" and profile["bundle_sha256"] is None
        elif bundle or profile["source"] == "deployment_bundle":
            assert profile["source"] == "deployment_bundle"
            assert len(profile["bundle_sha256"]) == 64
        frames = backend.frames()
        assert set(frames) == set(profile["cameras"]) == {"head", "left_wrist", "right_wrist"}
        for name, frame in frames.items():
            info = robot.camera(name)
            assert [info.width, info.height] == profile["cameras"][name]["image_size"]
            np.testing.assert_allclose(info.k, profile["cameras"][name]["camera_matrix"])
            np.testing.assert_allclose(info.position, frame.T_world_camera[:3, 3])
            np.testing.assert_allclose(info.rotation, frame.T_world_camera[:3, :3] @ np.diag([1, -1, -1]))
            assert robot.to_pixel(frame.to_world((51, 64), 0.5), name) == (51, 64)
        if scene == "cabinet":
            from rua_harness.benches.tron2.cabinet import locate, rack_view

            assert rack_view(frames["head"]).size
            assert np.isfinite(locate(frames["head"], Cabinet().slot)).all()
            backend.data.qpos[adapter.drive.start] += 0.05
            backend.wait(1)
        else:
            for arm in ("left", "right"):
                assert robot.goto(arm, by=(0, 0, 0.01)).ok
        session.frames()
        events = [json.loads(line) for line in (rec.dir / "events.jsonl").read_text().splitlines()]
        first, last = [e for e in events if e["kind"] == "camera_capture"]
        assert last["step"] == last["capture_step"] == backend.step
        assert last["capture_time_s"] == pytest.approx(backend.step * 0.04)
        for name, frame in backend.frames().items():
            current = last["cameras"][name]
            assert current["frame_id"] == session.host.views()[name].frame_id
            assert 0 < current["valid_depth_fraction"] <= 1
            np.testing.assert_allclose(current["rectified_intrinsics"], frame.K)
            np.testing.assert_allclose(current["camera_in_base_cv"], frame.T_world_camera)
            np.testing.assert_allclose(
                last["T_world_base"] @ frame.T_world_camera, camera_pose_cv(backend.model, backend.data, name), atol=1e-7
            )
            changed = not np.allclose(first["cameras"][name]["camera_in_base_cv"], frame.T_world_camera)
            assert changed == (name != "head" and scene != "cabinet")
        if scene == "cabinet":
            assert not np.allclose(first["T_world_base"], last["T_world_base"])
    finally:
        session.close()
        rec.close()
