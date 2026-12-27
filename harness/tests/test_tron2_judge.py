"""Private carry/release scoring from a 40 ms trace and independent final snapshot."""

import json
import math

import pytest

from rua_harness.benches.tron2.judge import evaluate


def _episode():
    rows = []

    def add(y, height, *, gripping=False, hold=0.0):
        step = 40 * (len(rows) + 1)
        position = [0.47, 0.14 + y, -0.46 + height]
        rows.append(
            dict(
                episode_id=23,
                step_id=step,
                sim_time_s=step / 1000.0,
                initial_red_block_m=[0.47, 0.14, -0.46],
                red_block_m=position,
                red_block_wxyz=[1.0, 0.0, 0.0, 0.0],
                continuous_hold_s=hold,
                left=dict(
                    opening=0.43 if gripping else 1.0,
                    requested_opening=0.0 if gripping else 1.0,
                    pad_forces_n=[10.0, 10.0] if gripping else [0.0, 0.0],
                    grasp_m=[0.47, 0.14 + y, -0.35],
                    tips_m=[[0.51, 0.14 + y, -0.37], [0.43, 0.14 + y, -0.37]],
                ),
                right=dict(pad_forces_n=[0.0, 0.0]),
            )
        )

    add(0.0, 0.0)
    add(0.0, 0.002, gripping=True)
    for i in range(25):
        add(min(0.08, max(0.0, (i - 14) * 0.01)), 0.08, gripping=True, hold=(i + 1) * 0.04)
    add(0.08, 0.045, gripping=True)
    add(0.08, 0.002, gripping=True)
    for _ in range(16):
        add(0.08, 0.0)
    return rows


def test_place_accepts_subframe_snapshot_and_quaternion_sign_flip():
    rows = _episode()
    final = dict(
        rows[-1],
        step_id=rows[-1]["step_id"] + 9,
        sim_time_s=rows[-1]["sim_time_s"] + 0.009,
        red_block_wxyz=[-1.0, 0.0, 0.0, 0.0],
    )
    result = evaluate(rows, final)
    assert result["success"] and result["settled"] and result["retreated"]
    assert result["placement_error_m"] < 1e-9
    assert result["target_center_m"] == pytest.approx([0.47, 0.22, -0.46])
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("failure", ["push", "drop", "timer_reset", "one_jaw", "no_lift", "short_hold"])
def test_cannot_join_disjoint_pickup_and_transport(failure):
    rows = _episode()
    if failure == "drop":
        rows[28]["red_block_m"][2] += 0.050
    if failure == "push":
        for row in rows[2:27]:
            row["red_block_m"][1] = 0.22
    if failure == "timer_reset":
        # A 1 ms contact loss between two adjacent logged poses.
        for row in rows[21:27]:
            row["continuous_hold_s"] -= 0.760
    if failure == "one_jaw":
        rows[21]["left"]["pad_forces_n"][0] = 0.0
    if failure == "no_lift":
        for row in rows:
            row["red_block_m"][2] = -0.46
    if failure == "short_hold":
        for row in rows:
            row["continuous_hold_s"] = min(row["continuous_hold_s"], 0.499)
    assert not evaluate(rows, rows[-1])["success"]


@pytest.mark.parametrize("failure", ["no_release", "right_contact", "wrong_y", "drift", "rotation", "tip", "grasp"])
def test_reject_unfinished_placement(failure):
    rows = _episode()
    if failure == "no_release":
        for row in rows[29:]:
            row["left"]["requested_opening"] = 0.0
    if failure == "right_contact":
        rows[-4]["right"]["pad_forces_n"] = [1.0, 0.0]
    if failure == "wrong_y":
        for row in rows[29:]:
            row["red_block_m"][1] += 0.010
    if failure == "drift":
        rows[-5]["red_block_m"][0] += 0.002
    if failure == "rotation":
        rows[-5]["red_block_wxyz"] = [math.cos(0.02), math.sin(0.02), 0.0, 0.0]
    if failure == "tip":
        rows[-1]["left"]["tips_m"][0] = [0.47, 0.22, -0.44]
    if failure == "grasp":
        rows[-1]["left"]["grasp_m"] = [0.47, 0.22, -0.44]
    assert not evaluate(rows, rows[-1])["success"]


@pytest.mark.parametrize("failure", ["missing", "episode", "duplicate", "nan", "invalid_force"])
def test_inconsistent_trace_is_a_failed_verdict(failure):
    rows = _episode()
    if failure == "missing":
        rows.pop(10)
    if failure == "episode":
        rows[1]["episode_id"] = 8
    if failure == "duplicate":
        rows.insert(1, rows[0])
    if failure == "nan":
        rows[18]["left"]["pad_forces_n"][1] = math.nan
    if failure == "invalid_force":
        rows[21]["right"]["pad_forces_n"] = [False, False]
    verdict = evaluate(rows, rows[-1])
    assert not verdict["success"]
    assert verdict["reason"] == "invalid_trace"
    json.dumps(verdict, allow_nan=False)


@pytest.mark.parametrize("fault", ["none", "static", "rolling", "drift", "mixed"])
def test_mobile_requires_dock_world_frame_and_brakes(fault):
    rows = _episode()
    for i, r in enumerate(rows):
        r.update(
            task_arm="left",
            object_frame="world",
            hand_world=r["left"],
            mobile=dict(
                chassis_pose=[0 if i == 0 else 0.16, 0, 0, 1, 0, 0, 0],
                lift_m=0 if i == 0 else 0.0566,
                wheels_rad_s=[0] * 4,
            ),
        )
    import copy

    prefix = [copy.deepcopy(rows[1]) for _ in range(7)]
    for r in prefix:
        r["left"]["pad_forces_n"] = [0, 0]
    rows[1:1] = prefix
    for i, r in enumerate(rows):
        r.update(step_id=(i + 1) * 40, sim_time_s=(i + 1) * 0.04)
    if fault == "static":
        rows[0]["mobile"]["chassis_pose"][0] = 0.16
    elif fault == "rolling":
        rows[8]["mobile"]["wheels_rad_s"][1] = 0.2
    elif fault == "drift":
        rows[-1]["mobile"]["chassis_pose"][0] = 0.19
    elif fault == "mixed":
        rows[5].pop("object_frame")
    score = evaluate(rows, rows[-1])
    assert score["success"] == (fault == "none"), score
