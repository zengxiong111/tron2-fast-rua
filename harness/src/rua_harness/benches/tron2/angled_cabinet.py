"""Vision-guided angled reach and extraction using the DAM lift column."""

import json

import cv2
import numpy as np

from .policy_tools import dispatch

MENU = """Move the silver puck from the open cabinet onto the side table. Choose ONE action.
CLOSE: clamp the puck at grasp depth.
DESCEND: only when docked, reach diagonally into the cabinet with open fingers to grasp depth.
DOCK: drive the chassis forward from the starting position and lower the torso.
FINISH: end only after releasing the puck on the side table.
LIFT: with both finger contacts after CLOSE, raise the torso to clear the ring.
LOWER: over the side table, lower the torso to placement height.
RELEASE: at placement height, open the fingers.
TRANSFER: after WITHDRAW, drive sideways to carry the raised puck over the side table.
WITHDRAW: reverse the chassis with the puck lifted, keeping the lift column raised.
ABORT: stop if the grasp failed.
Do not repeat actions. Reply with the next action name only."""
OPTIONS = ["ABORT", "CLOSE", "DESCEND", "DOCK", "FINISH", "LIFT", "LOWER", "RELEASE", "TRANSFER", "WITHDRAW"]
REQUIRES = {
    "DESCEND": "DOCK",
    "CLOSE": "DESCEND",
    "LIFT": "CLOSE",
    "WITHDRAW": "LIFT",
    "TRANSFER": "WITHDRAW",
    "LOWER": "TRANSFER",
    "RELEASE": "LOWER",
    "FINISH": "RELEASE",
}


def _drive(robot, turn, *, lift, n, vx=0.0, vy=0.0):
    call = dict(tool="drive", args=dict(vx=vx, vy=vy, wz=0, lift=lift, n=n))
    turn.setdefault("call", call)
    segment = dict(call=call)
    turn.setdefault("segments", []).append(segment)
    result = robot.drive(**call["args"])
    segment["result"] = result
    turn["result"] = result
    if max(map(abs, result["wheels_rad_s"])) > 0.1:
        raise ValueError("brake failed")
    return result


def _transfer(robot, turn, goal_y, raised):
    """Correct lateral travel from stopped base feedback, allowing for wheel steering."""
    for segment in range(4):
        state = robot.state()
        if state.left["contacts"] != 2:
            raise ValueError("lost contact during transfer")
        remaining = goal_y - state.mobile["base_pose"][1]
        if abs(remaining) <= 0.020:
            return
        if segment == 3:
            raise ValueError("side table outside lateral travel tolerance")
        n = min(100, max(1, round(abs(remaining) / (0.16 * 0.04))))
        _drive(robot, turn, vy=0.16 if remaining > 0 else -0.16, lift=raised, n=n)


def control(
    robot,
    decide,
    turns,
    target,
    world,
    *,
    pitch,
    yaw,
    roll=0,
    dx=0,
    dy=0.009,
    dz=0.005,
    lift_m=0.034,
    hover_m=0,
    entry_m=0,
    narrow=False,
):
    """Use the observed world-space surface point and current base pose for each reach."""
    history = []
    stage = "starting position, mobile chassis too far from the cabinet to reach"
    rejected = []
    feedback = ""
    raised = slide = goal_y = None
    for _ in range(24):
        image = robot.image("head" if not history else "left_wrist")
        contacts = robot.state().left["contacts"]
        prompt = (
            f"{MENU}\nCompleted: {', '.join(history) or 'none'}\n"
            f"Current position: {stage}. Finger contacts: {contacts}.\n{feedback}Next action:"
        )
        if rejected:
            prompt += f" Previous attempts refused at this position: {', '.join(rejected)}. Select a different action."
        name = decide(prompt, cv2.resize(image, (224, 168)), [a for a in OPTIONS if a not in rejected])
        turn = turns[-1]
        if name == "ABORT":
            raise ValueError("policy stopped")
        if name in history or (name in REQUIRES and REQUIRES[name] not in history):
            rejected.append(name)
            turn["rejected"] = f"{name} already completed" if name in history else f"{name} requires {REQUIRES[name]}"
            feedback = f"Rejected: {turn['rejected']}. Choose a different action.\n"
            continue
        feedback = ""
        if name == "FINISH":
            return

        # Use feedback after inference. The chassis can settle and the grasp can slip.
        state = robot.state()
        mobile = state.mobile
        rot, offset = world(mobile)
        p = rot.inv().apply(target - offset)
        if name in ("LIFT", "WITHDRAW", "TRANSFER", "LOWER") and state.left["contacts"] != 2:
            raise ValueError("missing bilateral contact")
        call = None
        if name == "DOCK" and not history:
            goal_y = mobile["base_pose"][1] + 0.640
            reach = 0.456 if narrow else 0.478
            n = round((p[0] - reach - 0.007) / 0.004)
            slide = float(np.clip(-0.445 - p[2], 0, 0.08))
            if not 25 <= n <= 50 or slide < lift_m:
                raise ValueError("outside docking or column travel range")
            _drive(robot, turn, vx=0.10, lift=slide, n=int(n))
            stage = "docked, fingers open"
        elif name == "DESCEND":
            if hover_m:
                for offset in [entry_m, 0] if entry_m else [0]:
                    waypoint = dict(
                        tool="goto",
                        args=dict(
                            arm="left",
                            xyz=(p + [dx - offset, dy, dz + hover_m]).tolist(),
                            pitch=pitch,
                            yaw=yaw,
                            roll=roll,
                            path="line",
                            gentle=True,
                        ),
                    )
                    approach = dispatch(robot, json.dumps(waypoint)).result
                    turn["entry" if offset else "approach"] = dict(call=waypoint, result=approach)
                    if not approach.get("ok", False):
                        raise RuntimeError(f"approach failed: {approach}")
            xyz = (p + [dx, dy, dz]).tolist()
            call = dict(
                tool="goto",
                args=dict(arm="left", xyz=xyz, pitch=pitch, yaw=yaw, roll=roll, path="line", gentle=True),
            )
            stage = "grasp depth"
        elif name == "CLOSE":
            call = dict(tool="gripper", args=dict(arm="left", opening="close", force=100 if narrow else 80, speed=35))
            stage = "grasp depth, close commanded"
        elif name == "LIFT":
            # Positive lift_Joint lowers the torso. Keep the arm configuration fixed.
            raised = max(0.0, mobile["lift_m"] - lift_m)
            result = _drive(robot, turn, lift=raised, n=15)
            if mobile["lift_m"] - result["lift_m"] <= 0.02:
                raise ValueError("insufficient measured column travel")
            stage = "puck lifted inside cabinet"
        elif name == "WITHDRAW":
            if narrow:
                for speed, steps in [(0.060, 77), (0.09, 32)]:
                    if robot.state().left["contacts"] != 2:
                        raise ValueError("lost contact during withdrawal")
                    _drive(robot, turn, vx=-speed, lift=raised, n=steps)
            else:
                _drive(robot, turn, vx=-0.09, lift=raised, n=88)
            stage = "outside cabinet, holding puck away from side table"
        elif name == "TRANSFER":
            if (rot.apply(state.left.at) + offset)[0] > 0.30:
                raise ValueError("grasp point has not cleared the cabinet")
            _transfer(robot, turn, goal_y, raised)
            stage = "raised over side table"
        elif name in ("LOWER", "RELEASE"):
            # Bound the measured grasp point inside the table, allowing for the disk radius.
            x, y, _ = rot.apply(state.left.at) + offset
            if not (0.100 <= x <= 0.400 and 0.605 <= y <= 1.075):
                raise ValueError("grasp point outside side table")
            if name == "LOWER":
                # The table and shelf are level. Leave 9 mm for loaded wrist sag and release.
                result = _drive(robot, turn, lift=slide - 0.009, n=15)
                if abs(result["lift_m"] - (slide - 0.009)) > 0.01:
                    raise ValueError("column missed placement height")
                stage = "placement height on side table, clamp closed"
            else:
                call = dict(tool="gripper", args=dict(arm="left", opening="open", force=80, speed=35))
                stage = "fingers opened on side table"
        else:
            raise ValueError(f"invalid action {name} at {stage}")

        if call is not None:
            turn["call"] = call
            result = dispatch(robot, json.dumps(call)).result
            turn["result"] = result
            if not result.get("ok", True):
                raise RuntimeError(f"motion failed: {result}")
        turn["action_step"] = robot.state().step
        rejected.clear()
        history.append(name)
    raise RuntimeError("turn budget")
