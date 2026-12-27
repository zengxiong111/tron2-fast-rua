"""Private task evaluation from OEMRuntime measurements. Never expose these inputs to the policy."""

import math


def _vector(values, size):
    if len(values) != size or not all(type(v) in (float, int) and math.isfinite(v) for v in values):
        raise ValueError("invalid measurement")
    return values


def _samples(trace, final):
    # The worker can append a new sample after snapshot() returns.
    end = final["step_id"]
    initial = _vector(final["initial_red_block_m"], 3)
    rows = [r for r in tuple(trace) if r["step_id"] < end] + [final]
    previous = 0
    for r in rows:
        step = r["step_id"]
        if (
            r["episode_id"] != final["episode_id"]
            or type(step) is not int
            or not 0 < step - previous <= 40
            or (step != end and step % 40)
            or not math.isclose(r["sim_time_s"], step / 1000.0, abs_tol=1e-6)
            or _vector(r["initial_red_block_m"], 3) != initial
        ):
            raise ValueError("inconsistent episode or sampling")
        previous = step
        _vector(r["red_block_m"], 3)
        if not math.isclose(math.hypot(*_vector(r["red_block_wxyz"], 4)), 1.0, abs_tol=1e-5):
            raise ValueError("invalid cube orientation")
        left = r["left"]
        hold = r["continuous_hold_s"]
        _vector((hold, left["opening"], left["requested_opening"]), 3)
        if not 0 <= hold <= step / 1000.0 + 1e-6:
            raise ValueError("invalid hold duration")
        for arm in ("left", "right"):
            if min(_vector(r[arm]["pad_forces_n"], 2)) < 0:
                raise ValueError("invalid pad force")
    return rows


def _carried(rows, initial, goal):
    """Check one uninterrupted grip ending in a near-table setdown.

    Keep only the last contiguous stretch of two-jaw cube contact. A second
    grab or a later shove must not inherit credit from an earlier pickup.
    """

    def pinched(r):
        return min(r["left"]["pad_forces_n"]) > 0

    last = next((i for i in reversed(range(len(rows))) if pinched(rows[i])), -1)
    if last < 0:
        return None, None
    start = last
    while start > 0 and pinched(rows[start - 1]):
        start -= 1

    # The runtime increments its timer every 1 ms only while both jaws
    # remain loaded AND the cube is high enough. Its start step must stay
    # constant, including between the 40 ms trace samples.
    origin = None
    crossed = False
    error = None
    arrived = False
    for r in rows[start : last + 1]:
        p = r["red_block_m"]
        hold = r["continuous_hold_s"]
        distance = math.dist(p[:2], goal[:2])
        if p[2] - initial[2] < 0.060 or hold <= 0:
            # Descent ends the continuous-height timer. Crossing the table
            # horizontally at low height cannot substitute for a carry.
            arrived = arrived and distance < 0.010
            origin = None
            continue
        since = r["step_id"] - round(hold * 1000)
        if since != origin:
            origin = since if math.dist(p[:2], initial[:2]) < 0.010 else None
            crossed = arrived = False
        if origin is not None:
            crossed |= initial[1] + 0.010 < p[1] < goal[1] - 0.010
            if crossed and hold >= 0.5:
                error = distance if error is None else min(distance, error)
                arrived = distance < 0.010
    return last if arrived else None, error


def _judge(rows):
    final = rows[-1]
    initial, position = final["initial_red_block_m"], final["red_block_m"]
    goal = [initial[0], initial[1] + 0.080, initial[2]]
    last, carry_error = _carried(rows, initial, goal)
    placement_error = math.dist(position, goal)
    # Reject dropping from height, pushing into the goal after release,
    # and leaving either hand in contact with the object.
    released = (
        last is not None
        and last < len(rows) - 1
        and math.dist(rows[last]["red_block_m"], goal) < 0.010
        and rows[last + 1]["left"]["requested_opening"] > rows[last]["left"]["opening"]
        and final["left"]["opening"] > rows[last]["left"]["opening"] + 0.02
        and all(math.dist(r["red_block_m"], goal) < 0.010 for r in rows[last + 1 :])
    )
    # At least 0.5 s of rest, including the sample immediately before the
    # window. Quaternion signs can flip without any physical rotation.
    cutoff = final["step_id"] - 500
    tail = [r for r in rows if r["step_id"] > cutoff - 40]
    q = final["red_block_wxyz"]
    settled = tail[0]["step_id"] <= cutoff and all(
        abs(r["red_block_m"][2] - initial[2]) < 0.001
        and math.dist(r["red_block_m"], position) < 0.001
        and min(math.dist(r["red_block_wxyz"], q), math.dist(r["red_block_wxyz"], [-x for x in q]))
        < 2 * math.sin(math.radians(1.0) / 4)
        and not any(r[arm]["pad_forces_n"][i] for arm in ("left", "right") for i in (0, 1))
        for r in tail
    )
    # Both distal markers and the grasp point must be clear of the cube.
    hand = final["left"]
    tips = hand["tips_m"]
    retreated = len(tips) == 2 and all(math.dist(_vector(p, 3), position) >= 0.060 for p in [hand["grasp_m"], *tips])
    checks = {
        "no_continuous_carry": last is not None,
        "outside_target": placement_error < 0.010,
        "not_released_at_target": released,
        "not_settled": settled,
        "hand_not_retracted": retreated,
    }
    reason = next((name for name, ok in checks.items() if not ok), "success")
    return dict(
        source="mujoco_pick_place",
        success=reason == "success",
        reason=reason,
        target_center_m=goal,
        initial_red_block_m=initial,
        final_red_block_m=position,
        placement_error_m=placement_error,
        carry_error_m=carry_error,
        held_through_carry=last is not None,
        released=released,
        settled=settled,
        retreated=retreated,
        continuous_hold_s=max(r["continuous_hold_s"] for r in rows),
        lift_m=max(r["red_block_m"][2] - initial[2] for r in rows),
    )


def evaluate(trace, final):
    """Judge a left-hand pickup and 80 mm +Y placement. Return a JSON-compatible verdict."""
    try:
        return _judge(_samples(trace, final))
    except (KeyError, TypeError, ValueError, OverflowError, IndexError):
        return dict(source="mujoco_pick_place", success=False, reason="invalid_trace")
