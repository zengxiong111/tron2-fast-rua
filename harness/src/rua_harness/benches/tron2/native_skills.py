"""Feedback-driven interpretation of individual intents in the Isaac simulator.

The caller owns inference and exposure timing. This module never prompts a
model, reads simulator truth or sends a command. Re-evaluate after each call.
"""

from dataclasses import asdict

import numpy as np
from tron2_sim.deployment import pose_matrix

from .native_cabinet import HEIGHT, RADIUS, camera_barrier, grip_detected, rack_front
from .native_vision import detect, side_hint


def payload_mask(points, top):
    """Match only measured material inside the stepped part specification, in world metres."""
    d = points - top
    z = -d[:, 2]
    r = np.linalg.norm(d[:, :2], axis=1)
    tol = 0.0015  # Depth quantization and contour sampling.
    radius = np.select(
        [z <= HEIGHT - 0.012 + tol, z <= HEIGHT - 0.008 + tol], [RADIUS, 0.87 * RADIUS], default=0.73 * RADIUS
    )
    return (z >= -tol) & (z <= HEIGHT + tol) & (r <= radius + tol)


class Skills:
    """Use the left gripper and DAM chassis. All remembered locations are in world metres."""

    def __init__(self, motion):
        self.motion = motion
        self.source = self.offset = self.release = None
        self.table = self.hint = self.barrier = None
        self.info = {}

    def _observe(self, top):
        if self.source is None:
            if top is None:
                raise ValueError("no measured metal top")
            source = np.asarray(top.world, dtype=float)
            if source.shape != (3,) or not np.isfinite(source).all():
                raise ValueError("invalid metal top coordinates")
            heading = self.rot[:, 0].copy()
            heading[2] = 0
            heading /= np.linalg.norm(heading)
            edge, bounds = rack_front(self.frames["head"], source, heading, bounds=True)
            self.source, self.heading, self.edge, self.bounds = source, heading, edge, bounds
            self.neutral = self.motion.tcp().copy()
        elif not self.holding and self.offset is None and top is not None and self.observation != self.row["step_id"]:
            delta = np.subtract(top.world, self.source)
            if np.linalg.norm(delta) < 0.009:
                self.source = self.source + 0.5 * delta
        self.top = top
        self.observation = self.row["step_id"]

        self.pick = self.rot.T @ (self.source - self.origin)
        pad = self.origin + self.rot @ self.motion.pad_center()
        error = pad - self.source
        self.inside = np.linalg.norm(error[:2]) < 0.006 and -0.015 < error[2] < 0.001
        tcp = self.origin + self.rot @ self.motion.tcp()
        if self.holding and self.offset is None:
            if not self.inside:
                raise ValueError("contact does not enclose the measured part")
            self.offset = self.rot.T @ (self.source - tcp)
        if not self.holding and self.offset is not None and self.release is None:
            raise ValueError("bilateral grasp lost")
        self.part = tcp + self.rot @ self.offset if self.holding else self.source
        self.rise = self.part[2] - self.source[2]
        self.clear = (self.source - self.part) @ self.heading + self.edge - RADIUS
        lateral = (self.part - self.source) @ [-self.heading[1], self.heading[0], 0]
        self.outside = lateral <= self.bounds[0] - 0.09 or lateral >= self.bounds[1] + 0.09

        wrist = self.frames["left_wrist"][3][:3, 3]
        face = camera_barrier(self.frames["head"], self.heading, wrist[2], self.source, self.edge)
        if face is not None:
            self.barrier = face if self.barrier is None else min(self.barrier, face)
        self.camera_gap = None if self.barrier is None else float(self.barrier - wrist @ self.heading)
        region = None if self.barrier is None else (*self.heading[:2], self.barrier - 0.062)
        if self.table and region and self.heading @ self.table.xyz > region[2]:
            self.table = None
        supports = [c for f in self.frames.values() for c in detect(*f, kind="table", halfspace=region)]
        best = max(supports, key=lambda c: c.radius_m, default=None)
        if best and (self.table is None or best.radius_m > self.table.radius_m + 0.018):
            self.table = best
        if self.table is None:
            self.hint = side_hint(*self.frames["head"]) or self.hint
        goal = self.table or self.hint
        self.delta = None if goal is None else self.rot.T @ (np.array(goal.xyz) + [0, 0, HEIGHT] - self.part)
        self.gap = None if not self.table else float(self.part[2] - self.table.xyz[2] - HEIGHT)
        self.over = bool(self.table and np.linalg.norm(self.delta[:2]) + RADIUS + 0.009 < self.table.radius_m)
        self.info.update(
            source=self.source.tolist(),
            pad=pad.tolist(),
            aligned=bool(self.inside),
            part=self.part.tolist() if self.holding else None,
            rise_m=float(self.rise),
            clearance_m=float(self.clear),
            outside=bool(self.outside),
            camera_gap_m=self.camera_gap,
            rack_edge_m=float(self.edge),
            lateral_limits_m=self.bounds.tolist(),
            table=asdict(self.table) if self.table else None,
            hint=asdict(self.hint) if self.hint else None,
            delta_m=None if self.delta is None else self.delta.tolist(),
            gap_m=self.gap,
            over=self.over,
        )

    def _cloud(self, target=None):
        m = self.motion
        points = np.vstack([m.obstacles(f, target) for f in self.frames.values()])
        if not len(points):
            raise ValueError("empty obstacle cloud")
        self.info["obstacle_samples"] = len(points)
        m.update(dict(self.row, obstacle_points_base=points))
        m.account_for_contact(self.row)
        return points

    def _drive(self, dx=0.0, dy=0.0, dz=0.0):
        slide = self.row["mobile"]["lift_m"]
        low, high = self.motion.lift_range
        if not low - 0.0005 <= slide - dz <= min(high, 0.22) + 0.0005:
            raise ValueError("torso lift out of working range")
        lift = float(np.clip(slide - dz, low, min(high, 0.22)))
        length = float(np.hypot(dx, dy))
        if max(length, abs(lift - slide)) < 0.0005:
            raise ValueError("no available drive travel")
        speed = min(0.16 if dy else 0.095, max(0.035, length / 1.6))
        duration = max(length / speed, abs(dz) / 0.12, 0.6)
        n = int(np.ceil(duration / 0.04))
        if not 1 <= n <= 100:
            raise ValueError("excessive drive")
        vx, vy = float(dx / (n * 0.04)), float(dy / (n * 0.04))
        t = np.arange(1, n + 1) * 0.04
        sweep = np.column_stack((vx * t, vy * t, np.sign(dz) * np.minimum(0.12 * t, abs(dz))))
        self.info["drive_m"] = sweep[-1].tolist()
        points = self._cloud()
        if dz < 0 and self.holding and self.over:
            top = self.top
            if top is not None and top.camera == "left_wrist" and np.linalg.norm(self.part - top.world) <= 0.009:
                # The workpiece is not stationary in a sweep of a loaded hand.
                # This exception is local to the loaded fingers and this exposure.
                world = points @ self.rot.T + self.origin
                held = payload_mask(world, top.world)
                bottom = top.world[2] - HEIGHT
                if bottom + dz < self.table.xyz[2] + 0.003:
                    raise ValueError("insufficient payload clearance over support")
                below = (~held) & (np.linalg.norm(world[:, :2] - top.world[:2], axis=1) < RADIUS + 0.003)
                if np.any(below & (world[:, 2] < bottom) & (world[:, 2] > bottom + dz - 0.003)):
                    raise ValueError("obstacle under held workpiece")
                self.motion.mark_held_samples("left", held)
                self.info["held_samples"] = int(held.sum())
        self.motion.check_drive(sweep)
        return dict(op="drive", vx=vx, vy=vy, wz=0.0, n=n, lift=lift)

    @staticmethod
    def _gripper(opening):
        return dict(op="gripper", arm="left", opening=opening, force=80, speed=35)

    def _acquire(self, close):
        if self.holding:
            if close:
                return None
            raise ValueError("already holding a load")
        if self.release is not None:
            raise ValueError("source has been vacated")
        if self.row["openings"][0] <= 0.97:
            if self.inside and self.row["requested_openings"][0] < 0.1:
                raise ValueError("closure without bilateral contact")
            return self._gripper(1.0)
        if self.inside:
            return self._gripper(0.0) if close else None
        if abs(self.pick[1]) > 0.39:
            raise ValueError("source outside docking corridor")
        shift = self.pick[0] - self.neutral[0]
        if abs(shift) > 0.34:
            raise ValueError("source outside docking range")
        if abs(shift) >= 0.025:
            return self._drive(dx=shift - np.sign(shift) * 0.006, dz=self.pick[2] + 0.445)

        self._cloud(self.source)
        options = self.motion.candidates(self.pick)
        self.info["candidate_count"] = len(options)
        self.info["path_rejections"] = []
        # Minimise insertion and travel among the currently feasible tilted IK solutions.
        for candidate in sorted(options, key=lambda c: c["joint_travel_rad"] + 3 * c["wrist_xyz"][0]):
            try:
                plan = self.motion.plan(candidate)
            except ValueError as exc:
                self.info["path_rejections"].append(str(exc))
                continue
            self.info["grasp"] = candidate
            return dict(op="move", q=plan.positions.tolist(), times=plan.timestamps.tolist(), grip=None)
        raise ValueError("no collision-free approach")

    def _carry(self, intent):
        if not self.holding:
            raise ValueError("no bilateral grasp")
        if self.over and intent == "transport":
            return None
        if self.over and self.gap < 0.015:
            raise ValueError("load already low over the support")
        if self.rise < 0.022 and not self.over:
            if self.row["mobile"]["lift_m"] + self.rise < 0.022:
                raise ValueError("insufficient vertical travel to clear the seat")
            return self._drive(dz=min(0.038 - self.rise, self.row["mobile"]["lift_m"]))
        if intent == "lift":
            return None
        if self.clear < 0.080 and not self.outside:
            return self._drive(dx=-min(0.35, 0.14 - self.clear))
        if intent == "extract":
            return None
        if self.delta is None:
            raise ValueError("no visible table or wood patch")
        dx, dy = self.delta[:2]
        if abs(dy) > 0.02:
            return self._drive(dy=np.clip(dy * (1 if self.table else 0.6), -0.55, 0.55))
        if not self.table:
            raise ValueError("no measured landing area")
        dx = float(np.clip(dx, -0.18, 0.18))
        if dx > 0 and (
            (not self.outside and dx + 0.08 > self.clear)
            or (self.camera_gap is not None and dx + 0.05 > self.camera_gap)
        ):
            raise ValueError("insufficient rack or wrist-camera clearance")
        if abs(dx) < 0.005:
            raise ValueError("no safe transport correction")
        return self._drive(dx=dx)

    def _place(self, lower):
        if self.release is not None:
            if self.holding or self.row["openings"][0] < 0.97:
                raise ValueError("release not confirmed")
            return None
        if not self.holding or not self.over or self.gap < -0.004:
            raise ValueError("no clear landing under the load")
        if lower and self.gap > 0.009:
            return self._drive(dz=0.007 - self.gap)
        if self.gap > 0.014:
            raise ValueError("release too high")
        self.release = self.part.copy()
        self.release[2] = self.table.xyz[2] + HEIGHT
        self.info["release_target"] = self.release.tolist()
        return self._gripper(1.0)

    def command(self, intent, row, frames, top):
        """Return one command, None for a satisfied intent, or refuse with ValueError."""
        self.row, self.frames = row, frames
        self.holding = bool(grip_detected(row))
        self.info = dict(intent=intent, holding=self.holding, step_id=row["step_id"])
        if row["requested_openings"][0] < 0.1 and max(row["net_jaw_contacts_n"][:2]) > 1 and not self.holding:
            raise ValueError("lost or asymmetric jaw contact")
        if intent == "finish":
            if self.holding or self.release is None or row["openings"][0] < 0.97:
                raise ValueError("no confirmed release")
            return None
        base = pose_matrix(row["base_pose"])
        self.rot, self.origin = base[:3, :3], base[:3, 3]
        self._observe(top)
        if intent == "locate":
            return None
        if intent in ("approach", "grasp"):
            return self._acquire(intent == "grasp")
        if intent in ("lift", "extract", "transport"):
            return self._carry(intent)
        if intent == "place_at":
            if self.release is None and not self.over:
                return self._carry("transport")
            return self._place(True)
        if intent in ("place", "release"):
            return self._place(intent == "place")
        raise ValueError("unknown intent")
