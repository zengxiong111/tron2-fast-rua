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


def _align_scan(robot, turn, world, scan_xy, grasp_offset, raised):
    """Register the loaded hand with the surveyed scanner center, in world XY."""
    for attempt in range(4):
        state = robot.state()
        if state.left["contacts"] != 2:
            raise ValueError("lost contact during transfer")
        rot, origin = world(state.mobile)
        # The loaded TCP sags forward/back relative to the unloaded grasp.
        # In the 1 kg disc trial seating restored about 6 mm of forward reach.
        predicted = rot.apply(state.left.at + grasp_offset + [0.006, 0, 0]) + origin
        error = np.asarray(scan_xy) - predicted[:2]
        turn.setdefault("registration", []).append(dict(predicted_m=predicted[:2].tolist(), residual_m=error.tolist()))
        if not np.all(np.isfinite(error)):
            raise ValueError("invalid scanner feedback")
        if abs(error[1]) <= 0.003:
            if abs(error[0]) > 0.007:
                raise ValueError("outside scanner fore-aft tolerance")
            return
        if attempt == 3:
            raise ValueError("outside scanner lateral tolerance")
        if attempt == 0:
            # Reserve 3% for steering yaw and coasting. Re-measure after braking.
            speed = 0.16
            n = round(abs(error[1]) * 0.970 / (speed * 0.04))
        else:
            speed = 0.04
            n = round(abs(error[1]) / (speed * 0.04))
        _drive(robot, turn, vy=speed if error[1] > 0 else -speed, lift=raised, n=max(1, min(100, n)))


def _register_physx(robot, turn, world, scan_xy, grasp_offset, raised, scanner=None, *, arm_trim=False):
    """Re-estimate the carried center after each brake, including chassis yaw."""
    for attempt in range(8):
        state = robot.state()
        if state.left["contacts"] != 2:
            raise ValueError("lost contact during transfer")
        rot, origin = world(state.mobile)
        predicted = rot.apply(state.left.at + grasp_offset + [0.006, 0, 0]) + origin
        delta = np.asarray(scan_xy) - predicted[:2]
        turn.setdefault("registration", []).append(dict(predicted_m=predicted[:2].tolist(), residual_m=delta.tolist()))
        distance = np.linalg.norm(delta)
        if not np.isfinite(distance) or distance > 0.8:
            raise ValueError("invalid station displacement")
        if scanner is not None and distance < 0.045:
            # Under load a short drive may stall while the wheel modules turn.
            # Refine against the visible label using arm and wheel feedback.
            reference = None
            for pulse in range(11):
                delta = scanner()
                state = robot.state()
                if state.left["contacts"] != 2:
                    raise ValueError("lost grip during optical registration")
                error = np.linalg.norm(delta)
                entry = dict(delta_m=delta.tolist())
                turn.setdefault("optical", []).append(entry)
                if error < 0.003:
                    return
                if pulse == 10:
                    break
                if not np.isfinite(error) or error > 0.05:
                    raise ValueError("label outside correction range")
                rot, _origin = world(state.mobile)
                if not arm_trim and (error < 0.016 or state.left.at[2] < -0.472):
                    # Wheel stiction dominates very low speeds. Short, braked pulses
                    # avoid extending the loaded wrist past the IK limit.
                    velocity = rot.inv().apply([*delta, 0]) * (0.14 / error)
                    _drive(
                        robot,
                        turn,
                        lift=raised,
                        vx=float(velocity[0]),
                        vy=float(velocity[1]),
                        n=max(1, round(error / 0.0056)),
                    )
                    continue
                shift = rot.inv().apply([*delta, 0]) * min(1.0, 0.024 / error)
                # Restore nominal loaded joint setpoint before applying the XY shift.
                goal = np.array(state.left.at) + shift + [0.007, 0, 0.010]
                if arm_trim:
                    # Keep the rolling axes stationary during short optical
                    # corrections. Re-observe the disc after each loaded move.
                    # Hold the same nominal grasp height to avoid cumulative sag.
                    # The loaded TCP can settle well behind its command.
                    # Integrate optical residuals from the last commanded
                    # pose to avoid adding that deflection on every update.
                    if reference is not None:
                        goal = reference + shift
                    goal[2] = -0.446
                    reference = goal.copy()
                cmd = dict(
                    tool="goto",
                    args=dict(arm="left", xyz=goal.tolist(), pitch=0, yaw=-35, roll=0, path="line", gentle=True),
                )
                entry["call"] = cmd
                result = dispatch(robot, json.dumps(cmd)).result
                entry["result"] = result
                if not result.get("ok") and not result.get("moved"):
                    raise ValueError(f"optical correction failed: {result}")
            raise ValueError("optical alignment did not converge")
        if distance < 0.003:
            return
        if attempt == 7:
            raise ValueError("station alignment did not converge")
        # Use short low-speed corrections after the main lateral transfer.
        direction = rot.inv().apply([*delta, 0])[:2] / distance
        speed = 0.16 if distance > 0.1 else min(0.05, distance / 0.36)
        ticks = int(np.clip(round(distance / (0.04 * speed)), 1, 100))
        vx, vy = (direction * speed).tolist()
        _drive(robot, turn, vx=vx, vy=vy, lift=raised, n=ticks)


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
    scan_xy=None,
    physx=False,
    resume_history=(),
    scanner=None,
):
    """Use the observed world-space surface point and current base pose for each reach."""
    history = list(resume_history)
    stage = "starting position, mobile chassis too far from the cabinet to reach"
    rejected = []
    feedback = ""
    raised = slide = goal_y = grasp_offset = None
    if history:
        if not physx or "DOCK" not in history:
            raise ValueError("expected docked live session")
        stage = f"continuing after {history[-1]}"
        mobile = robot.state().mobile
        slide = mobile["lift_m"]
        if "LIFT" in history:
            raised = slide
            slide += lift_m
            grasp_offset = np.array([-dx, -dy, -dz])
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
            if scan_xy is not None:
                grasp_offset = p - state.left.at
            # Positive lift_Joint lowers the torso. Keep the arm configuration fixed.
            raised = max(0.0, mobile["lift_m"] - lift_m)
            result = _drive(robot, turn, lift=raised, n=15)
            if mobile["lift_m"] - result["lift_m"] <= 0.02:
                raise ValueError("insufficient measured column travel")
            stage = "puck lifted inside cabinet"
        elif name == "WITHDRAW":
            if narrow:
                for speed, steps in [(0.060, 77), (0.09, 33 if scan_xy is not None else 32)]:
                    if robot.state().left["contacts"] != 2:
                        raise ValueError("lost contact during withdrawal")
                    _drive(robot, turn, vx=-speed, lift=raised, n=steps)
            else:
                _drive(robot, turn, vx=-0.09, lift=raised, n=88)
            stage = "outside cabinet, holding puck away from side table"
        elif name == "TRANSFER":
            if (rot.apply(state.left.at) + offset)[0] > 0.30:
                raise ValueError("grasp point has not cleared the cabinet")
            if physx:
                _register_physx(robot, turn, world, scan_xy, grasp_offset, raised, scanner)
            elif scan_xy is None:
                _transfer(robot, turn, goal_y, raised)
            else:
                _align_scan(robot, turn, world, scan_xy, grasp_offset, raised)
            stage = "raised over side table"
        elif name in ("LOWER", "RELEASE"):
            # Bound the measured grasp point inside the table, allowing for the disk radius.
            x, y, _ = rot.apply(state.left.at) + offset
            if not (0.100 <= x <= 0.400 and 0.605 <= y <= 1.075):
                raise ValueError("grasp point outside side table")
            if name == "LOWER":
                # Keep the loaded wrist clear of its coupled limit as the puck seats.
                placement_lift = slide - (0.014 if scan_xy is not None else 0.009)
                if physx:
                    # Account for any extra sag following a loaded arm correction.
                    placement_lift -= float(np.clip(-0.456 - state.left.at[2], 0, 0.028))
                result = _drive(robot, turn, lift=placement_lift, n=15)
                if abs(result["lift_m"] - placement_lift) > 0.01:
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
