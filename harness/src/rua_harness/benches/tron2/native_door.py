"""One visual Fast-RUA request, then a bounded right-hand door skill on the native bridge."""

import argparse
import json
import os
import re
from pathlib import Path

import cv2
import httpx
import numpy as np
from tron2_sim.deployment import pose_matrix

from .native_grounded import sha
from .native_io import CAMERAS, Bridge
from .native_motion import NativeMotion
from .native_single_task import dump, request_body
from .native_vision import _geometry

TASK = "Open the door by its handle and go into the next room."
GRAMMAR = r'''root ::= "{\"door_color\":" name ",\"handle_color\":" name ",\"robot_actions\":[" name ("," name)* "]}"
name ::= "\"" [a-zA-Z0-9_ -]+ "\""'''


def query(model, images):
    body = request_body(model, [(images, None)], free=True, task_first=True, seed=42, task=TASK)
    body["grammar"] = GRAMMAR
    return body


def infer(root, endpoint, model):
    images = [(root / "frames" / f"000-{cam}.jpg").read_bytes() for cam in CAMERAS]
    body = query(model, images)
    with httpx.Client(base_url=endpoint, trust_env=False) as client:
        req = client.build_request("POST", "chat/completions", json=body, timeout=180)
        dump(
            root / "protocol.json",
            dict(
                task=TASK,
                grammar=GRAMMAR,
                cameras=CAMERAS,
                model=model,
                request_sha256=sha(req.content),
                input_sha256=[sha(b) for b in images],
            ),
        )
        reply = client.send(req)
        reply.raise_for_status()
    response = reply.json()
    dump(root / "response.json", response)
    choice = response["choices"][0]
    if choice["finish_reason"] != "stop":
        raise ValueError("incomplete answer")
    answer = choice["message"]["content"]
    print("Fast-RUA", answer, flush=True)
    return json.loads(answer)


def parse_plan(answer):
    if not isinstance(answer, dict) or set(answer) != {"door_color", "handle_color", "robot_actions"}:
        raise ValueError("unexpected response")
    if str(answer["door_color"]).lower() not in {"teal", "turquoise", "blue", "blue-green", "green", "cyan"}:
        raise ValueError("unsupported door finish")
    if str(answer["handle_color"]).lower() not in {"gold", "yellow", "brass", "golden", "orange"}:
        raise ValueError("unsupported handle finish")
    actions = answer["robot_actions"]
    if not isinstance(actions, list) or len(actions) != 3 or not all(isinstance(a, str) for a in actions):
        raise ValueError("unsupported action list")
    grip, swing, enter = [a.lower().replace("_", " ") for a in actions]
    if not re.fullmatch(r"(grip|grasp|grab|hold) (the )?(door )?handle", grip):
        raise ValueError("no handle grasp")
    move = re.fullmatch(r"(pull|push|open)( (the )?(door|handle|door handle))?( open)?", swing)
    if not move:
        raise ValueError("unknown swing")
    if not re.fullmatch(
        r"(enter|go into|move into|walk into) (the )?(next )?room|(go|move|walk|pass) through (the )?door(way)?", enter
    ):
        raise ValueError("no room entry requested")
    return move.group(1)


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


def aperture(frame, target):
    """Estimate the swing from the current visible slab. No simulator angle is provided."""
    _, paint = masks(frame[0])
    xyz = points(frame, paint)
    dx, dy = (xyz[:, :2] - target["pivot"]).T
    radius = np.hypot(dx, dy)
    keep = (radius > 0.25) & (radius < 1.01) & (xyz[:, 2] > 0.16) & (xyz[:, 2] < 1.55) & (dx > -0.10)
    if keep.sum() < 200:
        raise ValueError("cannot see the swinging door")
    # Correct for the hinge pin offset from the near surface.
    angles = np.arctan2(dx[keep], -dy[keep]) + np.arcsin(0.043 / radius[keep])
    if np.ptp(np.quantile(angles, [0.25, 0.75])) > 0.11:
        raise ValueError("inconsistent door surface")
    return float(np.degrees(np.median(angles)))


def chassis(row):
    T = pose_matrix(row["mobile"]["chassis_pose"])
    return T[:2, 3], float(np.arctan2(T[1, 0], T[0, 0]))


def push(row, pivot):
    """Roll around the estimated pin. Open the jaws before braking so the free door can coast."""
    T = pose_matrix(row["mobile"]["chassis_pose"])
    x, y = (pivot - T[:2, 3]) @ T[:2, :2]
    rate = 0.285
    if not (0.60 < x < 1.04 and 0.25 < y < 0.85):
        raise ValueError("unexpected pivot")
    return dict(vx=float(rate * y), vy=float(-rate * x), wz=rate, n=27, lift=0.0, release_ms=840)


def velocity(row, goal):
    """Finite arc to a waypoint, recomputed after each bounded wheel command."""
    xy, yaw = chassis(row)
    if abs(yaw) > 0.65:
        raise ValueError("unexpected heading")
    delta = np.array(goal) - xy
    c, s = np.cos(yaw / 2), np.sin(yaw / 2)
    v = delta @ np.array([[c, -s], [s, c]]) / np.sinc(yaw / (2 * np.pi))
    displacement = np.array([v[0], v[1], -yaw])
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


def execute(root, bridge, motion, initial, answer):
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
        if intent == "pull":
            # A fixed travel limit protects the grasp when the door opens away
            # from the robot. Opposite swing is a controller recovery, logged separately.
            pad = motion.pad_center("right")
            plan = motion.plan_pad("right", pad - [0.005, 0.0, 0.0], motion.angles("right"))
            row, frames = command("move", q=plan.positions.tolist(), times=plan.timestamps.tolist())
            if not loaded(row):
                raise ValueError("lost grip during direction probe")
            swing = aperture(frames["head"], target)
            result["probe_deg"] = swing
            if abs(swing) > 0.3:
                raise ValueError("unexpected motion during pull")
            result["recovery"] = "blocked_pull_to_push"
            print("pull blocked, switching to inward swing", swing, flush=True)
        row, frames = command("drive", **push(row, target["pivot"]))
        if row["openings"][1] < 0.96 or max(row["net_jaw_contacts_n"][2:]) > 1.0:
            raise ValueError("failed release")
        print("released", flush=True)
        mid = target["midline"] + 0.020
        approach = np.array([target["pivot"][0] - 0.94, mid])
        for _ in range(3):
            xy, yaw = chassis(row)
            if abs(yaw) < 0.032 and np.linalg.norm(approach - xy) < 0.032:
                break
            row, frames = command("drive", **velocity(row, approach))
        xy, yaw = chassis(row)
        if abs(yaw) > 0.05 or abs(xy[1] - mid) > 0.045:
            raise ValueError("cannot align chassis with opening")
        for i in range(7):
            angle = aperture(frames["head"], target)
            events[-1]["estimated_deg"] = angle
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
        execute(args.out, bridge, motion, initial, answer)
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
