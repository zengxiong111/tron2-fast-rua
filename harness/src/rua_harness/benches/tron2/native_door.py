"""Fast-RUA swing decisions and feedback-controlled lever operation on a Mani-Sim bridge."""

import argparse
import json
import os
from pathlib import Path

import cv2
import httpx
import numpy as np
from tron2_sim.deployment import pose_matrix

from .door_policy import (
    GRAMMAR,
    RECOVERY_GRAMMAR,
    TASK,
    parse_plan,
    parse_recovery,
    query,
    recovery_query,
    recovery_task,
)
from .native_grounded import sha
from .native_io import CAMERAS, Bridge
from .native_motion import NativeMotion
from .native_single_task import dump
from .native_vision import _geometry


def infer(root, endpoint, model, index=0, previous=None):
    images = [(root / "frames" / f"{index:03d}-{cam}.jpg").read_bytes() for cam in CAMERAS]
    prefix = "recovery-" if previous else ""
    body = recovery_query(model, images, previous) if previous else query(model, images)
    with httpx.Client(base_url=endpoint, trust_env=False) as client:
        req = client.build_request("POST", "chat/completions", json=body, timeout=180)
        dump(
            root / f"{prefix}protocol.json",
            dict(
                task=recovery_task(previous) if previous else TASK,
                grammar=RECOVERY_GRAMMAR if previous else GRAMMAR,
                exposure=index,
                cameras=CAMERAS,
                model=model,
                request_sha256=sha(req.content),
                input_sha256=[sha(b) for b in images],
            ),
        )
        reply = client.send(req)
        reply.raise_for_status()
    response = reply.json()
    dump(root / f"{prefix}response.json", response)
    choice = response["choices"][0]
    if choice["finish_reason"] != "stop":
        raise ValueError("incomplete answer")
    answer = choice["message"]["content"]
    print("Fast-RUA", answer, flush=True)
    return json.loads(answer)


def points(frame, mask):
    rgb, depth, k, T = frame
    d, rays, origin = _geometry(depth, k, T)
    if d.shape != rgb.shape[:2]:
        raise ValueError("unaligned depth")
    v, u = np.where(mask & np.isfinite(d) & (d > 0))
    return origin + np.c_[u, v, np.ones(len(u))] @ rays.T * d[v, u, None]


def masks(rgb):
    red, green, blue = rgb.astype(float).transpose(2, 0, 1)
    brass = (red > 1.2 * green) & (green > 1.65 * blue) & (red > 85)
    paint = (blue > 1.4 * red) & (green > 1.35 * red) & (green > 40)
    return brass, paint


def locate(frames):
    """Fit an X-normal door, its visible latch-side edge and a horizontal brass lever. Recheck in wrist depth."""
    head = frames["head"]
    brass, paint = masks(head[0])
    count, labels, stats, _ = cv2.connectedComponentsWithStats(brass.astype("uint8"))
    candidates = []
    for i in range(1, count):
        if stats[i, -1] < 120:
            continue
        xyz = points(head, labels == i)
        if len(xyz) < 100:
            continue
        # Isolate the front of the bar from the deeper spindle and rosette.
        front_x = np.quantile(xyz[:, 0], 0.1)
        xyz = xyz[abs(xyz[:, 0] - front_x) < 0.004]
        if len(xyz) < 100:
            continue
        lo, hi = np.quantile(xyz, [0.02, 0.98], axis=0)
        dx, dy, dz = hi - lo
        if dx < 0.009 and 0.1 < dy < 0.18 and 0.015 < dz < 0.05:
            center = (lo + hi) / 2
            center[0] = lo[0] + 0.015
            candidates.append(center)
    if len(candidates) != 1:
        raise ValueError("expected one horizontal brass handle")
    center = candidates[0]
    wrist = frames["right_wrist"]
    w = points(wrist, masks(wrist[0])[0]) - center
    w = w[(abs(w) < [0.02, 0.075, 0.019]).all(1)]
    if len(w) < 80 or np.ptp(w[:, 1]) < 0.065:
        raise ValueError("right wrist disagrees with head")
    surface = w[abs(w[:, 0] + 0.015) < 0.003]
    if len(surface) < 60:
        raise ValueError("missing wrist face")
    lo, hi = np.quantile(surface, [0.02, 0.98], axis=0)
    if hi[1] - lo[1] < 0.10 or hi[2] - lo[2] < 0.016:
        raise ValueError("occluded handle")
    center[1:] += (lo[1:] + hi[1:]) / 2
    panel = points(head, paint)
    panel = panel[(panel[:, 0] > center[0] + 0.07) & (panel[:, 0] < center[0] + 0.12)]
    if len(panel) < 3000:
        raise ValueError("door plane not visible")
    edge = np.quantile(panel[:, 1], [0.002, 0.998])
    if not 0.72 < np.ptp(edge) < 1.02:
        raise ValueError("door width is outside the supported range")
    # The head can crop the hinge edge. Use the observed latch edge and nominal slab width.
    pivot = [float(np.median(panel[:, 0]) + 0.044), float(edge[0] + 0.979)]
    return dict(center=center.tolist(), pivot=pivot, midline=float(edge[0] + 0.49), wrist_samples=len(w))


def aperture(frame, target, *, toward=False):
    """Estimate the swing from the current visible slab. No simulator angle is provided."""
    _, paint = masks(frame[0])
    xyz = points(frame, paint)
    dx, dy = (xyz[:, :2] - target["pivot"]).T
    if toward:
        # When viewed from the hinge side the pivot lies on the visible face.
        dx += 0.044
    radius = np.hypot(dx, dy)
    keep = (
        (radius > 0.25)
        & (radius < 1.01)
        & (xyz[:, 2] > 0.16)
        & (xyz[:, 2] < 1.55)
        & (dx < 0.10 if toward else dx > -0.10)
    )
    if keep.sum() < 200:
        raise ValueError("cannot see the swinging door")
    # Correct for the hinge pin offset from the near surface.
    angles = np.arctan2(dx[keep], -dy[keep]) + np.arcsin((0.0 if toward else 0.043) / radius[keep])
    if np.ptp(np.quantile(angles, [0.25, 0.75])) > 0.11:
        raise ValueError("inconsistent door surface")
    return float(np.degrees(np.median(angles)))


def chassis(row):
    T = pose_matrix(row["mobile"]["chassis_pose"])
    return T[:2, 3], float(np.arctan2(T[1, 0], T[0, 0]))


def depress(motion, degrees=23):
    """Move the fingers along the lever arc and rotate their normal with it."""
    angle = np.deg2rad(degrees)
    offset = 0.067 * np.array([0, np.cos(angle) - 1, -np.sin(angle)])
    return motion.plan_pad("right", motion.pad_center("right") + offset, [0, 0, -90 - degrees])


def swing_drive(row, pivot, direction, remaining=None):
    """Push and coast, or back around the pin while maintaining a loaded grasp."""
    T = pose_matrix(row["mobile"]["chassis_pose"])
    if direction not in ("push", "pull"):
        raise ValueError("unknown swing")
    away = direction == "push"
    axis = np.asarray(pivot) if away else np.asarray(pivot) - [0.044, 0]
    x, y = (axis - T[:2, 3]) @ T[:2, :2]
    if not (0.60 < x < 1.08 and 0.25 < y < 0.85):
        raise ValueError("unexpected pivot")
    if away:
        return dict(vx=float(0.285 * y), vy=float(-0.285 * x), wz=0.285, n=27, lift=0.0, release_ms=840)
    # The swerve modules understeer during sustained reverse rolling.
    # Retain the grip through deceleration so the lever cannot hook a fingertip.
    arc = 47 if remaining is None else remaining
    if not 3 < arc <= 58:
        raise ValueError("unsafe pull segment")
    n = max(24, int(np.ceil(np.deg2rad(arc) / (0.04 * 0.255))))
    rate = float(-np.deg2rad(arc) / (0.04 * n))
    return dict(vx=float(rate * y), vy=float(-rate * x), wz=rate * 1.085, n=n, lift=0.0)


def velocity(row, goal, heading=0.0):
    """Finite arc to a waypoint, recomputed after each bounded wheel command."""
    xy, yaw = chassis(row)
    if max(abs(yaw), abs(heading)) > 2:
        raise ValueError("unexpected heading")
    delta = np.array(goal) - xy
    c, s = np.cos((yaw + heading) / 2), np.sin((yaw + heading) / 2)
    v = delta @ np.array([[c, -s], [s, c]]) / np.sinc((yaw - heading) / (2 * np.pi))
    displacement = np.array([v[0], v[1], heading - yaw])
    seconds = max(0.6, abs(displacement).max() / 0.275)
    n = min(100, int(np.ceil(seconds / 0.04)))
    vx, vy, wz = displacement / max(seconds, n * 0.04)
    return dict(vx=float(vx), vy=float(vy), wz=float(wz), n=n, lift=0.0)


def loaded(row):
    forces = np.asarray(row["net_jaw_contacts_n"][2:])
    return bool(
        forces.shape == (2,) and np.isfinite(forces).all() and min(forces) > 0.5 and 0.15 < row["openings"][1] < 0.8
    )


def summary(row):
    xy, yaw = chassis(row)
    return dict(
        step=row["step_id"], xy=xy.tolist(), yaw=yaw, opening=row["openings"][1], forces=row["net_jaw_contacts_n"][2:]
    )


def bypass_leaf(row, frames, target, events, command, *, resume_turn=False):
    """Back off the open leaf and steer around its free edge in the cleared lounge."""
    px, py = target["pivot"]
    outer = px - 1.935
    rear = py + 1.16
    mid = target["midline"] + 0.012

    def track(row, frames, goal, heading, attempts=5, *, bend=False):
        for _ in range(attempts):
            xy, yaw = chassis(row)
            if abs(heading - yaw) < 0.055 and np.linalg.norm(goal - xy) < 0.048:
                return row, frames
            # Keep rolling through the intermediate bend instead of asking
            # the swerve modules to reverse direction for a small correction.
            if bend and abs(heading - yaw) < 0.145 and np.linalg.norm(goal - xy) < 0.10:
                return row, frames
            row, frames = command("drive", **velocity(row, goal, heading))
        xy, yaw = chassis(row)
        if abs(heading - yaw) >= 0.055 or np.linalg.norm(goal - xy) >= 0.048:
            raise ValueError("bypass waypoint not reached")
        return row, frames

    if not resume_turn:
        angle = aperture(frames["head"], target, toward=True)
        events[-1].update(estimated_deg=angle, toward=True)
        if angle > -92:
            raise ValueError("leaf still in the way")
        row, frames = track(row, frames, [chassis(row)[0][0], rear], -np.pi / 2)
        row, frames = track(row, frames, [outer, rear], -np.pi / 2)
        for _ in range(4):
            xy, yaw = chassis(row)
            if abs(yaw) < 0.055 and np.linalg.norm([outer, rear] - xy) < 0.048:
                break
            row, frames = command("drive", **velocity(row, [outer, rear]))

    # Wheel scrub can leave a residual heading error during an in-place
    # turn. Complete the bend while rolling, well behind the free edge.
    xy, yaw = chassis(row)
    if resume_turn and abs(yaw) < 0.145 and np.linalg.norm([outer, rear - 0.64] - xy) < 0.10:
        return track(row, frames, [outer, mid], 0)
    if not (-0.5 < yaw < 0.15 and np.linalg.norm([outer, rear] - xy) < 0.115):
        raise ValueError("outside the turning area")
    if abs(yaw) > 0.055:
        row, frames = track(row, frames, [outer, rear - 0.64], 0, bend=True)
    return track(row, frames, [outer, mid], 0)


def enter_room(row, frames, direction, target, events, command, *, resume_turn=False):
    """Align with the opening and traverse it with the arms stowed."""
    mid = target["midline"] + 0.012
    approach = np.array([target["pivot"][0] - 0.94, mid])
    if direction == "pull":
        row, frames = bypass_leaf(row, frames, target, events, command, resume_turn=resume_turn)
        # Inspect the far side of the panel from the outer lane, before
        # approaching the doorway. An open door can swing back after release.
        angle = aperture(frames["head"], target, toward=True)
        events[-1].update(estimated_deg=angle, toward=True)
        print("rechecked pull opening", angle, flush=True)
        if angle > -92:
            raise ValueError("door swung back into the route")
    for _ in range(3):
        xy, yaw = chassis(row)
        if abs(yaw) < 0.032 and np.linalg.norm(approach - xy) < 0.032:
            break
        row, frames = command("drive", **velocity(row, approach))
    traverse(row, frames, direction, target, events, command)


def traverse(row, frames, direction, target, events, command):
    mid = target["midline"] + 0.012
    xy, yaw = chassis(row)
    if direction == "pull" and (abs(yaw) > 0.05 or abs(xy[1] - mid) > 0.045):
        # Reorient the wheel modules with longitudinal runs in the clear
        # approach lane. Avoid an abrupt lateral-to-forward change at the jamb.
        for offset in (1.63, 0.99, 1.63, 0.99, 1.63, 0.99):
            if not (-1.55 < xy[0] < -0.47 and abs(xy[1] - mid) < 0.20 and abs(yaw) < 0.38):
                raise ValueError("outside the approach lane")
            goal = [target["pivot"][0] - offset, mid]
            row, frames = command("drive", **velocity(row, goal))
            xy, yaw = chassis(row)
            if offset > 1.5:
                angle = aperture(frames["head"], target, toward=True)
                events[-1].update(estimated_deg=angle, toward=True)
                print("backoff opening", angle, flush=True)
                if angle > -92:
                    raise ValueError("lost visual clearance after realignment")
            elif abs(yaw) < 0.05 and abs(xy[1] - mid) < 0.045:
                break
    if abs(yaw) > 0.05 or abs(xy[1] - mid) > 0.045:
        raise ValueError("cannot align chassis with opening")
    # On a pull the open door ends up behind the head camera after the bypass.
    for i in range(7 if direction == "push" else 0):
        angle = aperture(frames["head"], target)
        events[-1].update(estimated_deg=angle, toward=False)
        print("visible swing", angle, flush=True)
        if angle > 92.0:
            break
        if i == 6:
            raise ValueError("doorway still obstructed")
        row, frames = command("wait", n=25)
    # Keep both wrists and the stationary torso inside the measured opening.
    goal = np.array([target["pivot"][0] + 1.02, mid])
    for _ in range(4):
        xy, yaw = chassis(row)
        if abs(xy[1] - mid) > 0.06 or abs(yaw) > 0.08:
            raise ValueError("chassis drift")
        if goal[0] - xy[0] < 0.04:
            break
        row, frames = command("drive", **velocity(row, goal))
    if chassis(row)[0][0] < goal[0] - 0.04:
        raise ValueError("incomplete passage")


def execute(root, bridge, motion, initial, answer, reconsider):
    first, frames = initial
    events = [summary(first)]
    result = dict(completed=False)

    def observe():
        row, cameras = bridge.capture(root / "frames", len(events))
        motion.update(row, frames=cameras)
        events.append(summary(row))
        print("feedback", events[-1], flush=True)
        dump(root / "events.json", events)
        return row, cameras

    def command(op, **payload):
        events[-1]["command"] = dict(op=op, **payload)
        dump(root / "events.json", events)
        print("motor", op, payload if op != "move" else payload["times"][-1], flush=True)
        reply = bridge.call(op, **payload)
        events[-1]["end_step"] = reply["step_id"]
        return observe()

    try:
        intent = parse_plan(answer)
        result["intent"] = intent
        motion.update(first, frames=frames)
        parked = (motion.pad_center("right").copy(), motion.angles("right"))
        target = locate(frames)
        result["target"] = target
        print("visual", target, flush=True)
        # Reacquire before motor commands. Inference leaves the physics clock running.
        row, frames = observe()
        fresh = locate(frames)
        if np.linalg.norm(np.subtract(fresh["center"], target["center"])) > 0.005:
            raise ValueError("handle moved during inference")
        for clearance in (0.075, 0.0):
            base = pose_matrix(row["base_pose"])
            point = (target["center"] - base[:3, 3]) @ base[:3, :3]
            if not (0.4 < point[0] < 0.68 and -0.48 < point[1] < -0.12 and -0.45 < point[2] < -0.10):
                raise ValueError("handle outside workspace")
            motion.update(dict(row, obstacle_points_base=motion.obstacles(frames["head"])))
            plan = motion.plan_pad("right", point - [clearance, 0.0, 0.0], [0, 0, -90])
            row, frames = command("move", q=plan.positions.tolist(), times=plan.timestamps.tolist())
            actual = pose_matrix(row["base_pose"])
            world = actual[:3, 3] + actual[:3, :3] @ motion.pad_center("right")
            error = world - target["center"] + [clearance, 0, 0]
            events[-1]["error_m"] = error.tolist()
            if abs(error).max() > 0.012 or max(row["net_jaw_contacts_n"][2:]) > 1.0:
                raise ValueError("alignment check failed")
        row, frames = command("gripper", arm="right", opening=0.0, force=80, speed=35)
        if not loaded(row):
            raise ValueError("failed grasp")

        def move(plan):
            return command("move", q=plan.positions.tolist(), times=plan.timestamps.tolist())

        start = motion.pad_center("right")
        row, frames = move(depress(motion))
        lowered = float(start[2] - motion.pad_center("right")[2])
        result["lowered_m"] = lowered
        if not loaded(row) or not 0.018 < lowered < 0.036:
            raise ValueError("incomplete lever depression")
        direction = intent
        result["probes"] = []
        for attempt in range(2):
            # Both directions must demonstrate actual visible motion before the base rolls.
            reference = aperture(frames["head"], target)
            events[-1]["estimated_deg"] = reference
            sign = 1 if direction == "push" else -1
            test = motion.pad_center("right") + [sign * 0.009, 0.0, 0.0]
            row, frames = move(motion.plan_pad("right", test, motion.angles("right")))
            if not loaded(row):
                raise ValueError("lost grip during direction probe")
            angle = aperture(frames["head"], target)
            events[-1]["estimated_deg"] = angle
            gain = sign * (angle - reference)
            result["probes"].append(dict(direction=direction, index=len(events) - 1, gain_deg=gain))
            print("swing test", direction, gain, flush=True)
            if gain > 0.26:
                break
            if attempt or gain < -0.26:
                raise ValueError("swing not confirmed by depth")
            new_answer = reconsider(len(events) - 1, direction)
            direction = parse_recovery(new_answer, direction)
            result["recovery"] = new_answer
            row, frames = observe()
            if not loaded(row) or abs(aperture(frames["head"], target) - angle) > 0.25:
                raise ValueError("grasp or door moved during replanning")
        result["direction"] = direction
        row, frames = command("drive", **swing_drive(row, target["pivot"], direction))
        if direction == "pull":
            for _ in range(2):
                angle = aperture(frames["head"], target, toward=True)
                events[-1].update(estimated_deg=angle, toward=True)
                print("pull arc", angle, flush=True)
                if angle <= -94:
                    break
                if not loaded(row):
                    raise ValueError("lost grip while backing away")
                row, frames = command("drive", **swing_drive(row, target["pivot"], direction, 97.5 + angle))
            # Follow the returning lever up before spreading the jaws.
            if loaded(row):
                raised = motion.pad_center("right") + [0, 0.005, lowered]
                row, frames = move(motion.plan_pad("right", raised, [0, 0, -90]))
            row, frames = command("gripper", arm="right", opening=1.0, force=80, speed=35)
        if row["openings"][1] < 0.96 or max(row["net_jaw_contacts_n"][2:]) > 1.0:
            raise ValueError("failed release")
        print("released", flush=True)
        if direction == "pull":
            # A rolling wrist can brush the released lever and start the door
            # closing again. Withdraw along the tool line before rotating.
            retreat = motion.pad_center("right") - [0.105, 0, 0]
            row, frames = move(motion.plan_pad("right", retreat, motion.angles("right")))
            if max(row["net_jaw_contacts_n"][2:]) > 1.0:
                raise ValueError("handle still caught between fingertips")
        row, frames = move(motion.plan_pad("right", *parked))
        if np.linalg.norm(motion.pad_center("right") - parked[0]) > 0.014:
            raise ValueError("hand did not clear the handle")
        enter_room(row, frames, direction, target, events, command)
        result["completed"] = True
    except Exception as exc:
        result["error"] = str(exc)
        raise
    finally:
        result["step_id"] = events[-1]["step"]
        dump(root / "events.json", events)
        dump(root / "end.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True)
    parser.add_argument("--host")
    parser.add_argument("--endpoint", default="http://127.0.0.1:18187/v1")
    parser.add_argument("--model", default="Fast-RUA-4B-SFT")
    parser.add_argument("--dam-xml", default=os.getenv("DAM_XML"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.dam_xml:
        parser.error("supply DAM_XML or --dam-xml")
    motion = NativeMotion(args.dam_xml)
    bridge = Bridge(args.host, args.folder)
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        initial = bridge.capture(args.out / "frames", 0)
        answer = infer(args.out, args.endpoint, args.model)

        def reconsider(index, direction):
            return infer(args.out, args.endpoint, args.model, index, direction)

        execute(args.out, bridge, motion, initial, answer, reconsider)
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
