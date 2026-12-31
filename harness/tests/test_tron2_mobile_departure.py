import math
from types import SimpleNamespace

import pytest

from rua_harness.benches.tron2.mobile_departure import depart


def mobile(x=0.0, y=0.0, yaw=0.0, angles=None, saturated=()):
    return dict(
        chassis_pose=[x, y, 0, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)],
        steering_rad=angles or [0] * 4,
        effort=[0] + [-10.0 if i in saturated else 0.0 for i in range(4)] + [0] * 4,
        wheels_rad_s=[0] * 4,
        lift_m=0.0,
    )


class Robot:
    def __init__(self, *poses):
        self.poses = iter(poses)
        self.status = SimpleNamespace(mobile=mobile(), left=dict(contacts=0, opening=1))
        self.commands = []

    def state(self):
        return self.status

    def drive(self, **args):
        self.commands.append(args)
        self.status.mobile = next(self.poses)
        return self.status.mobile


def test_steer_and_remeasure():
    # Approximate post-lift orientations from the 18.9 mm short-retreat run.
    robot = Robot(
        mobile(angles=[-2.15, -2.15, -1.57, -1.57], saturated=(0, 1)),
        mobile(-0.003, -0.004, angles=[-2.7] * 4),
        mobile(-0.016, -0.004),
        mobile(-0.161, -0.005),
    )
    report = depart(robot)
    assert report["retreat_ok"] and report["reverse_m"] == pytest.approx(0.161)
    assert robot.commands[1]["vy"] < 0 and robot.commands[2]["vy"] == 0
    assert all(c["n"] <= 3 for c in robot.commands[1:3])
    assert robot.commands[-1]["n"] == 43


def test_measured_frame_and_completion():
    robot = Robot(mobile(yaw=math.pi / 2), mobile(y=-0.119, yaw=math.pi / 2), mobile(y=-0.175, yaw=math.pi / 2))
    report = depart(robot)
    assert report["retreat_ok"] and report["left_m"] == pytest.approx(0)
    assert robot.commands[-1]["n"] == 14


def test_saturation_cannot_trigger_unlimited_retries():
    stuck = mobile(-0.019, angles=[-3.14, -2.36, -3.14, -3.14], saturated=(1,))
    robot = Robot(mobile(), *[stuck] * 5)
    report = depart(robot)
    assert not report["retreat_ok"] and "steering" in report["reason"]
    assert len(robot.commands) == 6


@pytest.mark.parametrize(
    "pose, reason",
    [
        (mobile(), "stalled"),
        (mobile(-0.13, 0.031), "corridor"),
        (mobile(-0.21), "corridor"),
        (dict(mobile(-0.16), wheels_rad_s=[0, 0.2, 0, 0]), "brake"),
        (dict(mobile(-0.16), lift_m=0.02), "lift"),
        (mobile(-0.17, saturated=(1,)), "steering"),
    ],
)
def test_bad_feedback(pose, reason):
    robot = Robot(mobile(), pose)
    result = depart(robot)
    assert not result["retreat_ok"] and reason in result["reason"]
    assert len(robot.commands) == 2


def test_contact_blocks_departure():
    robot = Robot()
    robot.status.left["contacts"] = 1
    result = depart(robot)
    assert not result["retreat_ok"] and not robot.commands


def test_dispatch_refusal_is_not_retried():
    from rua_harness.kernel.host import CallFailed

    robot = Robot()

    def refuse(**args):
        robot.commands.append(args)
        raise CallFailed("NotExecuted", "motion refused")

    robot.drive = refuse
    result = depart(robot)
    assert not result["retreat_ok"] and result["reason"] == "motion refused"
    assert len(robot.commands) == 1


def test_delayed_brake_and_loaded_front_wheel():
    transverse = mobile(angles=[-1.65] * 4)
    delayed = dict(mobile(0.007, 0.01), wheels_rad_s=[0, 0.116, 0, 0])
    stopped = mobile(0.007, 0.01, angles=[-1.72, -2.57, -2.59, -2.57])
    robot = Robot(transverse, delayed, mobile(-0.036, 0.008), mobile(-0.169, 0.008))
    result = depart(robot, settle=lambda: stopped)
    assert result["retreat_ok"]
    assert result["segments"][1]["before_settle"] == delayed
    assert robot.commands[2]["n"] == 10 and robot.commands[2]["vy"] == 0
    robot = Robot(transverse, delayed)
    assert not depart(robot, settle=lambda: delayed)["retreat_ok"]
    assert len(robot.commands) == 2
