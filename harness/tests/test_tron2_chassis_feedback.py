import math
from types import SimpleNamespace

import pytest

from rua_harness.benches.tron2.chassis_feedback import audit, displacement, retreat, saturation


def mobile(x, y=0, yaw=0):
    return dict(
        chassis_pose=[x, y, 0, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)],
        steering_rad=[math.pi] * 4,
        effort=[0] * 9,
        wheels_rad_s=[0] * 4,
        lift_m=0,
    )


def test_body_frame():
    start = mobile(0, 0, math.pi / 2)
    assert displacement(start, mobile(0, -0.2, math.pi / 2))["reverse_m"] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        displacement(start, mobile(math.nan))


def run(*ends, correct=True):
    hand = dict(opening=1, contacts=0)
    robot = SimpleNamespace(state=lambda: SimpleNamespace(left=hand))
    turn = dict(segments=[dict(result=mobile(0))])
    replies = iter(ends)

    def drive(robot, turn, **args):
        result = next(replies)
        turn["segments"].append(dict(call=dict(tool="drive", args=args), result=result))
        return result

    retreat(robot, turn, mobile(0), drive, correct=correct)
    return audit(dict(exit_moves=turn["segments"]))


def test_steering_and_progress_gate():
    stalled = mobile(-0.019)
    stalled["effort"][2] = -10
    assert not run(stalled)["retreat_ok"]
    assert not run(mobile(-0.019), correct=False)["retreat_ok"]
    assert run(mobile(-0.090), mobile(-0.168))["retreat_ok"]
    with pytest.raises(ValueError, match="stalled"):
        run(mobile(0))
    with pytest.raises(ValueError, match="corridor"):
        run(mobile(-0.16, 0.05))


def test_trace_requires_contiguous_samples():
    commands = [dict(op="drive", vx=-0.09, vy=0, wz=0, step_id=18, n=2)]
    rows = [dict(step_id=t, mobile=dict(effort=[0, 0, -10, 0, 0])) for t in range(40, 900, 40)]
    assert saturation(rows, commands)["brake"]["saturated_samples"] == [0, 20, 0, 0]
    with pytest.raises(ValueError):
        saturation(rows[1:], commands)
