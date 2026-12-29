"""The native scan client must neither substitute a rendered image nor score a missed read."""

import base64

import cv2
import numpy as np
import pytest

pytest.importorskip("tron2_sim.observation")
from rua_harness.benches.tron2.changchun_live import CAMERAS, Station, exposure, mosaic, verdict


def encoded(array):
    return base64.b64encode(cv2.imencode(".png", array)[1]).decode()


def test_three_native_exposures_share_one_measured_pose():
    transform = np.eye(4)
    transform[:3, 3] = [0.1, 0.3, 0.58]
    frame = dict(
        rgb=encoded(np.full((12, 16, 3), [30, 40, 50], np.uint8)),
        depth=encoded(np.full((12, 16), 542, np.uint16)),
        K=[[10, 0, 8], [0, 10, 6], [0, 0, 1]],
        T=transform.tolist(),
        w=16,
        h=12,
    )
    row = dict(frames=dict.fromkeys(CAMERAS, frame), step_id=14)
    feedback = dict(step_id=14, sim_time_s=0.014, mobile=dict(base_pose=[0.1, 0.3, 0.5, 1, 0, 0, 0]))
    _, frames = exposure(row, feedback)
    assert frames["head"].to_world([8, 6]) == pytest.approx([0, 0, 0.622])
    assert mosaic(frames).shape == (504, 448, 3)
    assert mosaic(frames)[400, 325].tolist() == [50, 40, 30]
    with pytest.raises(ValueError, match="stale"):
        exposure(dict(row, step_id=10), feedback)
    del row["frames"]["right_wrist"]
    with pytest.raises(ValueError, match="stale"):
        exposure(row, feedback)


def test_scan_requires_bilateral_extraction_settle_release_precision_and_real_decode():
    cfg = Station(upper_pitch=0.24)
    row = dict(
        step_id=1150,
        score=dict(success=True, extracted_by=["left"], settled_s=0.51),
        contacts=[0, 0],
        openings=[1.0, 1.0],
        puck=[cfg.x + 0.002, cfg.y - 0.004, 0.747],
        qr=dict(expected="A", decoded="A", matched=True),
    )
    assert verdict(cfg, row)["success"]
    assert not verdict(cfg, dict(row, puck=[cfg.x + 0.004, cfg.y - 0.004, 0.747]))["success"]
    assert not verdict(cfg, dict(row, contacts=[1, 0]))["success"]
    assert not verdict(cfg, dict(row, score=dict(row["score"], settled_s=0.49)))["success"]
    for value in ["", "B"]:
        assert not verdict(cfg, dict(row, qr=dict(row["qr"], decoded=value)))["success"]


def test_trace_verdict_requires_carriage_and_no_late_drift():
    from rua_harness.benches.tron2.changchun_live_audit import inspect

    seat = dict(puck=[0.15, 0.78, 0.747], openings=[1, 1], contacts=[0, 0], pad_forces_n=[[0.0, 0.0], [0.0, 0.0]])
    rows = [dict(seat, step_id=i * 40) for i in range(1, 20)]
    scan = dict(seat, step_id=765, sim_time_s=0.765, score=dict(success=True, settled_s=0.6, extracted_by=["left"]))
    assert not inspect(rows, scan)["placement_ok"]
    rows[5].update(puck=[0.15, 0.78, 0.78], contacts=[2, 0], pad_forces_n=[[15, 16], [0, 0]])
    assert not inspect(rows, scan)["placement_ok"]
    rows[4].update(puck=[0.47, 0.14, 0.78], contacts=[2, 0], pad_forces_n=[[15, 16], [0, 0]])
    assert inspect(rows, scan)["placement_ok"]
    assert not inspect(rows, dict(scan, score=dict(scan["score"], settled_s=0.3)))["placement_ok"]
    rows[-1].update(puck=[0.154, 0.784, 0.747])
    assert not inspect(rows, scan)["placement_ok"]
    with pytest.raises(ValueError, match="consecutive"):
        inspect(rows[:6] + rows[7:], scan)


def test_optical_servo_uses_pixel_error_and_checks_contact():
    from types import SimpleNamespace

    from scipy.spatial.transform import Rotation

    from rua_harness.benches.tron2.angled_cabinet import _register_physx

    class Hand(dict):
        at = np.array([0.14, 0.78, -0.478])

    hand = Hand(contacts=2)
    calls = []

    def drive(**args):
        calls.append(args)
        return dict(wheels_rad_s=[0] * 4)

    robot = SimpleNamespace(state=lambda: SimpleNamespace(left=hand, mobile={}), drive=drive)

    def align(observations):
        values = iter(observations)
        _register_physx(
            robot,
            {},
            lambda _: (Rotation.identity(), np.zeros(3)),
            [0.15, 0.78],
            np.zeros(3),
            0.015,
            lambda: np.array(next(values)),
        )

    align([[0, 0.007], [0, 0.002]])
    assert len(calls) == 1
    assert calls[0]["vx"] == 0 and calls[0]["vy"] > 0
    with pytest.raises(ValueError, match="outside"):
        align([[0.06, 0]])
    hand["contacts"] = 1
    with pytest.raises(ValueError, match="contact"):
        align([[0.01, 0]])
    assert len(calls) == 1


def test_recenter_checks_scan_before_any_motion(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from rua_harness.benches.tron2 import changchun_live as live
    from rua_harness.benches.tron2 import changchun_qr as qr

    image = encoded(np.zeros((24, 24, 3), np.uint8))
    monkeypatch.setattr(live, "request", lambda op: {"scanner_png": image})

    def attempt(action):
        return live.recenter(None, lambda *_: action, SimpleNamespace(dir=tmp_path), Station(), False)

    with pytest.raises(ValueError, match="unregistered"):
        attempt("RECENTER")
    monkeypatch.setattr(qr, "decode", lambda _: dict(matched=True, offset_mm=1, xy_mm=[1, 0]))
    assert attempt("RECENTER") == []
    with pytest.raises(ValueError, match="policy stopped"):
        attempt("ABORT")
