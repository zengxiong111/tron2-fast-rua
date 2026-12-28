"""Directional jamb geometry and independent release checks without an Isaac runtime."""

import numpy as np
import pytest

pytest.importorskip("tron2_sim.oem_mobile")

from rua_harness.benches.tron2 import native_door_audit as audit


def box(x, width=0.32):
    return np.array([[x - 0.003, -width, 0.0]]), np.array([[x + 0.003, width, 1.8]])


@pytest.mark.parametrize(("direction", "x"), [("push", 0.219), ("pull", 0.275)])
def test_only_the_local_stop_is_narrower(direction, x):
    other = "pull" if direction == "push" else "push"
    boxes = [box(0), box(x, 0.49), box(0.45)]
    assert audit.crossing(boxes, direction)["min_frame_clearance_m"] == pytest.approx(-0.008)
    assert not audit.crossing(boxes, direction)["full_crossing"]
    assert audit.crossing(boxes, other)["full_crossing"]
    assert audit.crossing([box(0), box(x, 0.475), box(0.45)], direction)["min_frame_clearance_m"] == pytest.approx(
        0.007
    )
    assert not audit.crossing([box(0), box(0.18, 0.51), box(0.45)], direction)["full_crossing"]


def test_stop_planes_clip_forearm_triangles():
    verts = np.array([[0.15, 0.55, 1], [0.32, 0.4, 1], [0.32, 0.4, 1.2]])
    faces = np.array([[0, 1, 2]])
    for direction, (near, far, half_width) in audit.STOPS.items():
        xyz = audit.clip_slab(verts, faces, near, far)
        assert np.allclose([xyz[:, 0].min(), xyz[:, 0].max()], [near, far])
        assert bool(xyz[:, 1].max() > half_width) == (direction == "push")


def feedback(command=1.0, actual=1.0, forces=(0, 0), released=True):
    return dict(
        requested_openings=[1.0, command],
        openings=[1.0, actual],
        pad_forces_n=[[0, 0], list(forces)],
        score={"released": released},
    )


@pytest.mark.parametrize("change", [dict(command=0.99), dict(actual=0.96), dict(forces=(0, 0.01))])
def test_a_release_verdict_requires_both_clear_fingers_and_opening(change):
    with pytest.raises(ValueError, match="release telemetry"):
        audit.grip_states([feedback(**change)])
    rows = [feedback(0, 0.3, (0.5, 0.5), False), feedback(**change, released=False), feedback()]
    both, released = audit.grip_states(rows)
    assert both.tolist() == [True, False, False]
    assert released.tolist() == [False, False, True]


@pytest.mark.parametrize("change", [dict(actual=float("nan")), dict(command=1.1), dict(forces=(0, -1))])
def test_malformed_sensor_values_are_not_a_release(change):
    with pytest.raises(ValueError):
        audit.grip_states([feedback(**change)])


def test_departure_and_transit_require_distinct_minimum_angles(monkeypatch):
    # After a complete held latch cycle the open leaf may drift back on its own.
    # Check both angle gates even when all geometric margins remain positive.
    rows = [feedback(0, 0.3, (2, 2), False) for _ in range(18)] + [feedback() for _ in range(3)]
    for i, row in enumerate(rows):
        x = 0.219 if i == 19 else 0.8 if i == 20 else -0.4
        row.update(step_id=i * 40, mobile={"chassis_pose": [x]})
    rows[-1]["score"].update(
        unlocked_held=True,
        opened_after_unlock=True,
        spring_returned=True,
        unlock_step=200,
        open_step=520,
        return_step=720,
        held_push_s=0.7,
        held_push_deg=9,
        swing="push",
        peak_lever_deg=21,
        peak_bolt_retraction_m=0.022,
        peak_deg=92,
        open_deg=85,
    )
    angles = np.r_[np.clip(np.arange(18) - 8, 0, 9), 92.0, 85.0, 85.0]
    press = np.where((np.arange(21) > 4) & (np.arange(21) < 18), 21, 0)
    monkeypatch.setattr(audit, "mechanism", lambda _: (angles, press, 0.022 * (press > 0)))
    monkeypatch.setattr(audit, "bounds", lambda _, r: box(r["mobile"]["chassis_pose"][0]))
    monkeypatch.setattr(audit, "door_clearance", lambda *_: 0.01)
    monkeypatch.setattr(audit, "sweep_clearance", lambda *_: None)
    assert audit.score(None, rows, "push", 720)["success"]
    angles[18] = 91.99
    assert not audit.score(None, rows, "push", 720)["success"]
    angles[18:20] = [92.0, 84.99]
    assert not audit.score(None, rows, "push", 720)["success"]
    angles[19] = 85.0
    monkeypatch.setattr(audit, "door_clearance", lambda *_: 0.0)
    assert not audit.score(None, rows, "push", 720)["success"]


def test_parking_includes_final_camera_exposure_and_rejects_gaps():
    def sample(step, x, yaw):
        pose = [x, 0, 0, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        return dict(step_id=step, mobile=dict(chassis_pose=pose))

    rows = [sample(i * 40, 1.3, np.pi - 0.001) for i in range(7)]
    same = audit.parking_motion(rows, sample(250, 1.301, -np.pi + 0.001))
    assert same["settled"]
    assert same["parking_window_s"] == pytest.approx(0.21)
    assert same["parking_yaw_range_deg"] == pytest.approx(np.degrees(0.002))
    assert not audit.parking_motion(rows, sample(250, 1.31, np.pi))["settled"]
    assert not audit.parking_motion(rows, sample(250, 1.3, np.pi - 0.4))["settled"]
    with pytest.raises(ValueError, match="trace samples"):
        audit.parking_motion(rows[:1] + rows[2:], rows[-1])
