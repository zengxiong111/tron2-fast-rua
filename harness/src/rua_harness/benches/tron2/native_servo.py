"""Convert one model command to one Isaac bridge operation. No task policy or RPC."""

import math

import numpy as np
from tron2_sim.deployment import pose_matrix

from .native_io import CAMERAS
from .native_motion import NativeMotion
from .native_vision import unproject

_XYZ = ("forward_mm", "left_mm", "up_mm")
_ANGLES = ("pitch_deg", "yaw_deg", "roll_deg")
_FIELDS = {
    "base": _XYZ,
    "arm": ("arm", *_XYZ, *_ANGLES),
    "pixel": ("arm", "camera", "x1000", "y1000", "offset_z_mm", *_ANGLES),
    "gripper": ("arm", "opening_pct"),
}


def _validate(action):
    op = action.get("op") if isinstance(action, dict) else None
    if not isinstance(op, str) or op not in _FIELDS or set(action) != {"op", *_FIELDS[op]}:
        raise ValueError("unknown command or unexpected fields")
    if op != "base" and action["arm"] not in ("left", "right"):
        raise ValueError("invalid arm")
    if op == "pixel" and action["camera"] not in CAMERAS:
        raise ValueError("unknown camera")
    for key in _FIELDS[op]:
        if key in ("arm", "camera"):
            continue
        value = action[key]
        if type(value) is not int or abs(value) > 1000:
            raise ValueError(f"invalid integer for {key}")
        if key in _ANGLES and abs(value) > 180:
            raise ValueError("angle out of range")
        if key in ("x1000", "y1000") and value < 0:
            raise ValueError("pixel outside image")
        if key == "opening_pct" and not 0 <= value <= 100:
            raise ValueError("invalid gripper opening")
    return op


def _drive(delta, slide, bounds):
    # DAM's positive slide lowers the torso. Allow submillimetre feedback
    # noise at a joint stop. Reject larger moves rather than shortening them.
    x, y, z = map(float, delta)
    lift = slide - z
    low, high = bounds
    if not low - 0.0005 <= lift <= high + 0.0005:
        raise ValueError("lift out of range")
    # The bridge applies n ticks of 40 ms. The lift controller ramps at 0.12 m/s.
    duration = max(math.hypot(x, y) / 0.15, abs(z) / 0.12)
    n = math.ceil(duration / 0.04 - 1e-10)
    if not 1 <= n <= 100:
        raise ValueError("empty or excessive drive")
    vx, vy = x / (n * 0.04), y / (n * 0.04)
    t = np.arange(1, n + 1) * 0.04
    sweep = np.column_stack((vx * t, vy * t, np.sign(z) * np.minimum(0.12 * t, abs(z))))
    cmd = dict(op="drive", vx=vx, vy=vy, wz=0.0, n=n, lift=float(np.clip(lift, low, high)))
    return cmd, sweep


def _pixel(action, row, frames):
    # Project just the requested point. No nearest-target search or pose correction.
    _, depth, k, transform = frames[action["camera"]]
    h, w = depth.shape[:2]
    xy = (action["x1000"] * (w - 1) / 1000, action["y1000"] * (h - 1) / 1000)
    world = unproject(xy, depth, k, transform)
    base = pose_matrix(row["base_pose"])
    centre = base[:3, :3].T @ (world - base[:3, 3])
    centre[2] += action["offset_z_mm"] / 1000
    return centre


class Servo:
    """Accept base-frame millimetres, degrees and normalized camera pixels."""

    def __init__(self, dam_xml):
        self.motion = NativeMotion(dam_xml)

    def command(self, action, row, frames):
        """Return kwargs for bridge.call, or raise ValueError without issuing motion."""
        op = _validate(action)
        if op == "gripper":
            return dict(op="gripper", arm=action["arm"], opening=action["opening_pct"] / 100, force=80, speed=35)
        m = self.motion
        m.update(row)
        if op in ("base", "arm"):
            delta = np.array([action[key] for key in _XYZ]) / 1000
        if op == "base":
            cmd, sweep = _drive(delta, row["mobile"]["lift_m"], m.lift_range)
        else:
            arm = action["arm"]
            angles = np.array([action[k] for k in _ANGLES], dtype=float)
            if op == "arm":
                centre = m.pad_center(arm) + delta
                angles += m.angles(arm)
            else:
                centre = _pixel(action, row, frames)
            if not np.isfinite(centre).all() or np.linalg.norm(centre - m.pad_center(arm)) > 0.6:
                raise ValueError("invalid or excessive arm displacement")
        points = np.vstack([m.obstacles(frames[name]) for name in CAMERAS])
        m.update(dict(row, obstacle_points_base=points))
        m.account_for_contact(row)
        if op == "base":
            m.check_drive(sweep)
            return cmd
        plan = m.plan_pad(arm, centre, angles)
        return dict(op="move", q=plan.positions.tolist(), times=plan.timestamps.tolist(), grip=None)
