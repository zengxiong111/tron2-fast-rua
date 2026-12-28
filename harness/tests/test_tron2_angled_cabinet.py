"""Offline model decisions and DAM feedback for the side-table task."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rua_harness.benches.tron2.angled_cabinet import OPTIONS, control
from rua_harness.robot.results import Grip, Move


class Hand(dict):
    at = None


class Robot:
    def __init__(self, failure=None):
        self.failure = failure
        self.base = [-0.160, 0.025, 1.2666, 1, 0, 0, 0]
        self.hand = Hand(contacts=0)
        self.slide = 0
        self.drives = []
        self.grips = []

    def state(self):
        mobile = dict(base_pose=self.base.copy(), lift_m=self.slide, wheels_rad_s=[0] * 4)
        return SimpleNamespace(left=self.hand, mobile=mobile, step=len(self.drives))

    def image(self, cam):
        assert cam in ("head", "left_wrist")
        return np.zeros((48, 64, 3), np.uint8)

    def drive(self, *, vx, vy, wz, lift, n):
        assert wz == 0 and 1 <= n <= 100
        self.drives.append((vx, vy, lift, n))
        if vx or self.failure != "lift":
            self.slide = lift
        self.base[2] = 1.2666 - self.slide
        self.base[0] += vx * n * 0.04
        if vx < 0 and self.failure == "withdraw":
            self.hand["contacts"] = 0
        if vy:
            if self.failure == "slip":
                self.hand["contacts"] = 1
            if self.failure != "stuck":
                # Steering costs 38.4 mm of nominal travel on the first segment.
                self.base[1] += vy * n * 0.04 - (0.0384 if n == 100 else 0)
            if self.failure == "off_table":
                self.base[0] -= 0.25
        return self.state().mobile

    def goto(self, arm, xyz, pitch, yaw, roll, path, gentle):
        assert arm == "left" and path == "line" and gentle
        self.hand.at = xyz
        angles = pitch, yaw, roll
        return Move(arm, True, True, xyz, angles, xyz, angles)

    def gripper(self, arm, opening, **kwargs):
        self.grips.append(opening)
        self.hand["contacts"] = 2 if opening == "close" else 0
        return Grip(arm, 0.85 if opening == "close" else 1, 0.068, None)


def run(robot, actions, **settings):
    turns = []
    choices = iter(actions.split())

    def decide(prompt, rgb, options):
        assert set(options) <= set(OPTIONS) and rgb.shape == (168, 224, 3)
        if turns and "rejected" in turns[-1]:
            assert turns[-1]["rejected"] in prompt
            assert turns[-1]["action"] not in options
        name = next(choices)
        assert name in options
        turns.append(dict(action=name))
        return name

    def world(mobile):
        return Rotation.identity(), np.array(mobile["base_pose"][:3])

    control(
        robot,
        decide,
        turns,
        np.array([0.47, 0.14, 0.764]),
        world,
        pitch=50,
        yaw=-55,
        dx=-0.005162,
        dy=0.007372,
        dz=0.002,
        **settings,
    )
    return turns


def test_transfer_requires_feedback_and_a_model_release():
    robot = Robot()
    turns = run(robot, "DOCK DESCEND CLOSE LIFT WITHDRAW FINISH TRANSFER RELEASE LOWER RELEASE FINISH")
    assert [t["action"] for t in turns if "rejected" in t] == ["FINISH", "RELEASE"]
    assert [s["call"]["args"]["n"] for s in turns[6]["segments"]] == [100, 6]
    assert robot.base[1] == pytest.approx(0.025 + 0.640, abs=0.003)
    dock, lift, withdraw, first, correction, lower = robot.drives
    assert dock[0] > 0 and lift[0] == 0 and withdraw[0] < 0
    assert first[1] == correction[1] == 0.16
    assert lift[2] == withdraw[2] == first[2] == correction[2] == pytest.approx(dock[2] - 0.034)
    assert lower[2] == pytest.approx(dock[2] - 0.009)
    assert robot.grips == ["close", "open"]


@pytest.mark.parametrize(
    "failure,message",
    [
        ("slip", "lost contact"),
        ("stuck", "travel tolerance"),
        ("off_table", "outside side table"),
        ("lift", "insufficient measured column travel"),
    ],
)
def test_no_release_after_failed_motion(failure, message):
    robot = Robot(failure)
    with pytest.raises(ValueError, match=message):
        run(robot, "DOCK DESCEND CLOSE LIFT WITHDRAW TRANSFER LOWER RELEASE FINISH")
    assert robot.grips == ["close"]


def test_narrow_entry_and_stopped_withdrawal():
    robot = Robot()
    turns = run(
        robot,
        "DOCK DESCEND CLOSE LIFT WITHDRAW TRANSFER LOWER RELEASE FINISH",
        narrow=True,
        hover_m=0.012,
        entry_m=0.158,
        lift_m=0.024,
    )
    reach = turns[1]
    entry = reach["entry"]["call"]["args"]["xyz"]
    hover = reach["approach"]["call"]["args"]["xyz"]
    assert hover[0] - entry[0] == pytest.approx(0.158)
    assert hover[2] - reach["call"]["args"]["xyz"][2] == pytest.approx(0.012)
    assert len(turns[4]["segments"]) == 2
    assert robot.drives[2][2] == pytest.approx(robot.drives[0][2] - 0.024)


def test_stop_at_cabinet_if_grip_lost():
    robot = Robot("withdraw")
    with pytest.raises(ValueError, match="lost contact during withdrawal"):
        run(robot, "DOCK DESCEND CLOSE LIFT WITHDRAW", narrow=True)
    assert sum(vx < 0 for vx, *_ in robot.drives) == 1
    assert robot.grips == ["close"]


def test_scan_alignment_uses_hand_feedback_not_fixed_y_travel():
    robot = Robot()
    turns = run(
        robot,
        "DOCK DESCEND CLOSE LIFT WITHDRAW TRANSFER LOWER RELEASE FINISH",
        narrow=True,
        scan_xy=[0.1724, 0.780],
    )
    registration = turns[5]["registration"]
    assert turns[4]["segments"][-1]["call"]["args"]["n"] == 33
    assert turns[5]["segments"][0]["call"]["args"]["n"] == 97
    assert robot.drives[-1][2] == pytest.approx(robot.drives[0][2] - 0.014)
    assert registration[0]["residual_m"][1] == pytest.approx(0.640)
    assert registration[-1]["predicted_m"] == pytest.approx([0.1724, 0.780], abs=0.002)
    assert [segment["call"]["args"]["vy"] for segment in turns[5]["segments"]] == [0.16, 0.04]
    assert robot.grips == ["close", "open"]


@pytest.mark.parametrize(
    "failure, message", [("slip", "lost contact"), ("stuck", "lateral tolerance"), ("off_table", "fore-aft tolerance")]
)
def test_scan_alignment_fails_closed(failure, message):
    robot = Robot(failure)
    with pytest.raises(ValueError, match=message):
        run(
            robot,
            "DOCK DESCEND CLOSE LIFT WITHDRAW TRANSFER LOWER RELEASE FINISH",
            narrow=True,
            scan_xy=[0.1724, 0.780],
        )
    assert robot.grips == ["close"]


def test_small_scan_residual_does_not_trigger_stop_and_restart():
    class SteeringRobot(Robot):
        def drive(self, **kwargs):
            super().drive(**kwargs)
            if kwargs["vy"] > 0 and kwargs["n"] == 97:
                # Steering and coast add 16.8 mm, leaving a 2.4 mm residual.
                self.base[1] += 0.0168
            return self.state().mobile

    turns = run(
        SteeringRobot(),
        "DOCK DESCEND CLOSE LIFT WITHDRAW TRANSFER LOWER RELEASE FINISH",
        narrow=True,
        scan_xy=[0.1724, 0.780],
    )
    assert turns[5]["registration"][-1]["residual_m"][1] == pytest.approx(0.0024)
    assert len(turns[5]["segments"]) == 1
