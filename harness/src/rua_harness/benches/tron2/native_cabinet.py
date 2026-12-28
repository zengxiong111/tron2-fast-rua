"""Fast-RUA choosing tools, grasps and body displacements from live Isaac RGB-D."""

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import httpx
import numpy as np
from scipy.spatial.transform import Rotation

from .agent import choose
from .native_io import Bridge
from .native_motion import NativeMotion
from .native_vision import annotate, detect, side_hint

# No task phase, action prerequisites or table coordinates. Physical limits are
# recomputed at every exposure. The model can decline at any time.
TOOLS = {
    "BACK": "drive backward, pulling the gripper out of the rack",
    "CLOSE": "grasp workpiece here by closing both jaws",
    "DOCK": "drive to put a distant visual pick within the arm workspace and adjust torso",
    "FINISH": "report the task complete",
    "FORWARD": "move the gripper forward by driving the base",
    "LEFT": "strafe left toward a table or to explore",
    "LOWER": "descend vertically to a visible support",
    "OPEN": "release the part onto the table or open empty gripper",
    "RAISE": "raise gripper vertically for clearance",
    "REACH": "aim open fingers around the selected metal disk using angled IK",
    "RIGHT": "strafe right toward a table or to explore",
    "STOP": "abort",
}
GOAL = (
    "Move the round metal workpiece from the cabinet onto the separate wooden table. "
    "You control a wheeled TRON2 robot with its left hand. Top image: head. Bottom: left and right wrists. "
)
HEIGHT = 0.034  # part specification, metres
RADIUS = 0.034


def mosaic(frames, marks=None):
    def tile(name, w):
        rgb = frames[name][0]
        if marks and name in marks:
            rgb = annotate(rgb, marks[name])
        return cv2.resize(rgb, (w, w * 3 // 4), interpolation=cv2.INTER_AREA)

    return np.vstack([tile("head", 448), np.hstack([tile("left_wrist", 224), tile("right_wrist", 224)])])


def rack_front(frame, source, heading, *, bounds=False):
    """Estimate the near edge of the shelf under the disk from visible depths."""
    _, depth, K, T = frame
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
    points = T[:3, 3] + (np.c_[u, v, np.ones(len(u))] @ np.linalg.inv(K).T @ T[:3, :3].T) * depth[v, u, None]
    delta = points - source
    d = delta @ heading
    strip = (
        (abs(delta[:, 2] + HEIGHT) < 0.007)
        & (abs(delta @ [-heading[1], heading[0], 0.0]) < 0.125)
        & (d < 0)
        & (d > -0.40)
    )
    if strip.sum() < 100:
        raise ValueError("shelf edge not visible")
    edge = float(np.quantile(d[strip], 0.015))
    if not bounds:
        return edge
    # Use the observed upper rail / uprights for the sideways extent. The
    # table can be nearly flush with the shelf, so don't include that height.
    rail = (abs(d - edge) < 0.025) & (delta[:, 2] > 0.035) & (delta[:, 2] < 0.55)
    if rail.sum() < 80:
        raise ValueError("rack side limits not observed")
    lateral = delta[rail] @ [-heading[1], heading[0], 0.0]
    return edge, np.quantile(lateral, [0.005, 0.995])


def camera_barrier(frame, heading, wrist_z, source, edge):
    """Near face of the blue frame at wrist height, in the initial viewing direction."""
    rgb, d, k, t = frame
    r, _, b = rgb.astype(float).transpose(2, 0, 1)
    v, u = np.nonzero((b > 1.75 * r) & (b > 40) & np.isfinite(d) & (d > 0))
    points = t[:3, 3] + (np.c_[u, v, np.ones(len(u))] @ np.linalg.inv(k).T @ t[:3, :3].T) * d[v, u, None]
    forward = points @ heading
    rail = forward[(abs(points[:, 2] - wrist_z) < 0.055) & (abs(forward - source @ heading - edge) < 0.105)]
    return float(np.quantile(rail, 0.025)) if len(rail) >= 40 else None


def grip_detected(row):
    return (
        min(row["net_jaw_contacts_n"][:2]) > 1
        and 0.45 < row["openings"][0] < 0.99
        and row["requested_openings"][0] < 0.1
    )


def describe(delta):
    x, y, z = np.rint(delta * 1000).astype(int)
    return f"{abs(x)} mm {'forward' if x >= 0 else 'back'}, {abs(y)} mm {'left' if y >= 0 else 'right'}, {abs(z)} mm {'up' if z >= 0 else 'down'}"


class Unsafe(ValueError):
    """The requested operation is physically unsafe or undefined at this pose."""


class Policy:
    def __init__(self, args, bridge, client):
        self.motion = NativeMotion(args.dam_xml)
        self.args, self.bridge, self.client = args, bridge, client
        self.root = args.out
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "pictures").mkdir(exist_ok=True)
        self.deadline = time.monotonic() + args.timeout
        self.turns = []
        self.events = []
        self.source = self.table = self.hint = self.offset = self.release = None
        self.rejected = {}
        self.barrier = None
        self.flanking = False
        self.over = False

    def save(self):
        for key, items in (("turns", self.turns), ("events", self.events)):
            p = self.root / f"{key}.json"
            p.with_suffix(".tmp").write_text(json.dumps(items, indent=2, allow_nan=False))
            p.with_suffix(".tmp").replace(p)

    def ask(self, kind, prompt, options, marks=None):
        try:
            return choose(
                self.client,
                self.args.model,
                SimpleNamespace(dir=self.root),
                self.turns,
                GOAL + prompt,
                mosaic(self.frames, marks),
                list(options),
                self.deadline,
            )
        finally:
            self.turns[-1].update(kind=kind, step_id=self.row["step_id"])
            self.save()

    def local(self, xyz):
        return self.rot.inv().apply(np.asarray(xyz) - self.origin)

    def locate(self):
        proposals = {name: detect(*frame) for name, frame in self.frames.items()}
        if self.source is None:
            picks = proposals["head"]
            if not picks:
                raise Unsafe("no visual source")
            choice = self.ask(
                "source",
                "Which numbered raised disk on the lower shelf is the metal workpiece? "
                "Reply with its number or NONE if absent.",
                [str(i + 1) for i in range(len(picks))] + ["NONE"],
                {"head": picks},
            )
            if choice == "NONE":
                raise Unsafe("model rejected the visual source")
            self.source = np.array(picks[int(choice) - 1].xyz)
            self.heading = self.rot.apply([1.0, 0.0, 0.0])
            self.heading[2] = 0.0
            self.heading /= np.linalg.norm(self.heading)
            self.edge, self.limits = rack_front(self.frames["head"], self.source, self.heading, bounds=True)
            self.neutral = self.motion.tcp().copy()
        self.observed = [(name, c) for name, items in proposals.items() for c in items]
        if self.offset is None and self.release is None:
            matches = [c.xyz for _, c in self.observed if np.linalg.norm(c.xyz - self.source) < 0.009]
            if matches:
                self.source = np.median([self.source, *matches], axis=0)
        # Remember a patch only when its visible disk of free space is large
        # enough. A cropped corner is useful for exploration but never for release.
        wrist = self.frames["left_wrist"][3][:3, 3]
        face = camera_barrier(self.frames["head"], self.heading, wrist[2], self.source, self.edge)
        if face is not None:
            self.barrier = face if self.barrier is None else min(self.barrier, face)
        # Keep the landing on the approach side of the rail. The guard band
        # covers camera packaging and swerve-wheel tracking error.
        self.camera_gap = None if self.barrier is None else self.barrier - wrist @ self.heading
        region = None if self.barrier is None else (*self.heading[:2], self.barrier - 0.062)
        self.obs.update(camera_gap=self.camera_gap, front=self.barrier)
        supports = [(n, c) for n, f in self.frames.items() for c in detect(*f, kind="table", halfspace=region)]
        if self.table and region and self.heading @ self.table.xyz > region[2]:
            self.table = None

        best = max(supports, key=lambda pair: pair[1].radius_m, default=None)
        if best and (self.table is None or best[1].radius_m > self.table.radius_m + 0.018):
            name, _ = best
            targets = [c for n, c in supports if n == name]
            accepted = self.ask(
                "support",
                f"Which numbered free surface in the {name} image is on a tan wooden table? "
                "Select the widest safe visible surface. Return its number, or NONE if there is no wood.",
                [str(i + 1) for i in range(len(targets))] + ["NONE"],
                {name: targets},
            )
            if accepted != "NONE":
                self.table = targets[int(accepted) - 1]
        if self.table is None:
            hint = side_hint(*self.frames["head"])
            if hint is not None:
                self.hint = hint
        self.obs.update(
            source=self.source.tolist(),
            edge_offset=self.edge,
            disks=[(name, asdict(c)) for name, c in self.observed],
            supports=[(name, asdict(c)) for name, c in supports],
            table=asdict(self.table) if self.table else None,
            hint=asdict(self.hint) if self.hint else None,
        )

    def observe(self, i):
        self.row, self.frames = self.bridge.capture(self.root / "frames", i)
        s = self.row
        self.obs = dict(frame=i, step_id=s["step_id"])
        self.events.append(self.obs)
        self.origin = np.array(s["base_pose"][:3])
        self.rot = Rotation.from_quat(np.roll(s["base_pose"][3:], -1))
        self.slide = s["mobile"]["lift_m"]
        m = self.motion
        m.update(s, frames=self.frames)
        self.tcp = self.rot.apply(m.tcp()) + self.origin
        self.holding = grip_detected(s)
        self.locate()
        self.pick = self.local(self.source)
        self.open = s["openings"][0] > 0.97
        self.error = np.linalg.norm(self.source - self.tcp)
        pad = self.rot.apply(m.pad_center()) + self.origin
        self.inside = np.linalg.norm(pad[:2] - self.source[:2]) < 0.006 and -0.015 < pad[2] - self.source[2] < 0.001
        self.obs.update(pad=pad.tolist(), rail=self.limits.tolist())
        if self.holding and self.offset is None:
            self.offset = self.rot.inv().apply(self.source - self.tcp)
        if not self.holding and self.offset is not None and self.release is None:
            raise Unsafe("lost bilateral grasp")
        self.part = self.tcp + self.rot.apply(self.offset) if self.holding else self.tcp
        self.rise = self.part[2] - self.source[2]
        self.retreat = float((self.source - self.part) @ self.heading)
        self.clearance = self.retreat + self.edge - RADIUS
        lateral = (self.part - self.source) @ [-self.heading[1], self.heading[0], 0.0]
        self.flanking = not (self.limits[0] - 0.09 < lateral < self.limits[1] + 0.09)
        self.path = []
        if self.open and not self.holding and self.release is None and not self.inside:
            pts = m.obstacles(self.frames["head"], self.source)
            m.update(dict(s, obstacle_points_base=pts))
            self.path = m.candidates(self.pick)
        self.goal = self.table or self.hint
        self.delta = (
            None if not self.goal else self.rot.inv().apply(np.array(self.goal.xyz) + [0.0, 0.0, HEIGHT] - self.part)
        )
        self.gap = None if not self.table else self.part[2] - self.table.xyz[2] - HEIGHT
        self.over = bool(self.table and np.linalg.norm(self.delta[:2]) + RADIUS + 0.009 < self.table.radius_m)
        self.obs.update(
            tcp=self.tcp.tolist(),
            holding=self.holding,
            part_estimate=self.part.tolist() if self.holding else None,
            gap=self.gap,
            over=self.over,
            candidates=self.path,
            clearance=self.clearance,
        )
        self.obs["previews"] = self.preview()
        self.context = self.status()
        print(self.row["step_id"], self.context, flush=True)
        self.save()

    def status(self):
        if self.holding:
            text = f"Both jaws gripping disk. Disk raised {1000 * self.rise:.0f} mm above seat. "
        else:
            text = "Jaws OPEN, empty. " if self.open else "Jaws shut, empty. "
            if self.release is not None:
                text += "Part released over observed table. "
                if any(np.linalg.norm(np.array(c.xyz) - self.release) < 0.04 for _, c in self.observed):
                    text += "Disk seen on table. "
            else:
                text += f"Disk {self.pick[0] * 1000:.0f} mm ahead. "
                if self.inside:
                    text += "ALIGNED. Disk between fingers but NOT yet grasped. "
                else:
                    text += f"{len(self.path)} reachable angled grasps. Fingers {self.error * 1000:.0f} mm from disk. "
        text += f"Hand {'outside rack' if self.clearance > 0 or self.flanking else 'inside rack opening'}. "
        if self.holding and self.clearance < 0.080 and not self.flanking:
            text += "Sideways travel obstructed by rack. "
        if self.goal and self.holding:
            text += "Observed free wooden table center" if self.table else "Only table corner seen, explore toward it"
            text += " relative to hand: " + describe(self.delta) + ". "
        elif not self.goal:
            text += "Table not visible yet. "
        if self.holding and self.table:
            text += (
                "Disk safely over table. " if self.over else "Disk NOT over safe table area. "
            ) + f"Bottom height above table {1000 * self.gap:.0f} mm. "
        return text

    def preview(self):
        """Prune by the current collision envelope and explain predicted motion."""
        menu = dict(TOOLS)
        if not self.open or not self.inside:
            menu.pop("CLOSE")
        if self.open or (self.holding and (not self.over or not -0.004 <= self.gap <= 0.014)):
            menu.pop("OPEN")
        if not self.path or self.inside:
            menu.pop("REACH")
        else:
            menu["REACH"] = (
                f"bring fingers {self.error * 1000:.0f} mm to enclose the workpiece, {len(self.path)} IK solutions"
            )
        shift = self.pick[0] - self.neutral[0]
        if self.holding or self.inside or abs(self.pick[1]) > 0.39 or not 0.025 <= abs(shift) <= 0.34:
            menu.pop("DOCK")
        else:
            menu["DOCK"] = (
                f"move base {abs(shift) * 1000:.0f} mm {'forward' if shift > 0 else 'back'} to make disk reachable"
            )
        if self.slide < 0.015 or (self.holding and self.clearance < 0 and self.rise > 0.028):
            menu.pop("RAISE")
        elif self.inside and not self.holding:
            menu["RAISE"] = "lift EMPTY gripper away from the disk, leaving it behind"
        elif self.holding:
            menu["RAISE"] = "lift the gripped disk vertically higher"
        if not self.over or self.gap < 0.009:
            menu.pop("LOWER")
        elif self.gap:
            menu["LOWER"] = f"reduce drop height from {1000 * self.gap:.0f} mm to 7 mm"
        if (self.inside and not self.holding and self.release is None) or (
            self.holding and ((self.rise < 0.022 and not self.over) or (self.over and self.gap < 0.015))
        ):
            for key in ("LEFT", "RIGHT", "FORWARD", "BACK"):
                menu.pop(key)
        elif self.clearance < 0.080 and not self.flanking:
            for key in ("LEFT", "RIGHT", "FORWARD"):
                menu.pop(key)
            menu["BACK"] = f"withdraw {1000 * (0.14 - self.clearance):.0f} mm away from the cabinet for side clearance"
        else:
            for action, axis, sign in (("FORWARD", 0, 1), ("BACK", 0, -1), ("LEFT", 1, 1), ("RIGHT", 1, -1)):
                if self.goal and self.holding:
                    d = self.delta[axis] * sign
                    if action == "FORWARD" and (
                        (not self.flanking and d + 0.08 > self.clearance)
                        or (self.camera_gap is not None and max(0.02, d) + 0.05 > self.camera_gap)
                    ):
                        menu.pop(action)
                    elif self.over:
                        menu[action] = "shift an already aligned load horizontally, risk losing support"
                    elif d > 0.02:
                        menu[action] = f"drive {action.lower()} toward the visible table, reduce {d * 1000:.0f} mm gap"
                    else:
                        menu[action] = "drive away from the table, increase transport distance"
        if "OPEN" in menu and self.holding:
            menu["OPEN"] = "unclamp the metal disk here and leave it on the support"
            menu["FINISH"] = "cannot certify completion with fingers still closed"
        if self.release is not None:
            menu["FINISH"] = "end with workpiece placed on table and open jaws"
        return menu

    def action(self):
        history = [e["action"] for e in self.events if "action" in e and "reject" not in e]
        menu = {k: v for k, v in self.obs.get("previews", TOOLS).items() if k not in self.rejected}
        prompt = (
            f"Performed: {', '.join(history) or 'none'}. "
            + self.context
            + "\nChoose ONE useful next action for moving the disk. Available tools and their predicted effects:\n"
            + "\n".join(f"{k} = {v}" for k, v in menu.items())
            + "\nAvoid moving away from the object with empty hands. Do not drop the disk. "
            "FINISH only if disk already released on table. What is the best next action? Reply with its name."
        )
        return self.ask("action", prompt, menu)

    def quantity(self, label, values, ideal):
        options = sorted(set(int(round(v)) for v in values if v > 0))
        if len(options) < 2:
            raise Unsafe("insufficient motion range")
        result = self.ask(
            "distance",
            self.context
            + f"\nFor {label}, choose travel in mm. Based on sensor geometry the desired motion is {ideal:.0f} mm. "
            f"Which of {options} is closest? Output one number.",
            list(map(str, options)),
        )
        return int(result) / 1000

    def motor(self, op, **kwargs):
        self.obs["command"] = dict(op=op, **kwargs)
        self.save()
        row = self.bridge.call(op, **kwargs)
        self.obs["feedback"] = row
        self.save()

    def drive(self, dx=0.0, dy=0.0, slide=None):
        length = abs(dx) + abs(dy)
        speed = min(0.16 if dy else 0.095, max(0.035, length / 1.6))
        n = int(np.clip(round(length / speed / 0.04), 1, 100)) if length else 15
        lift = float(self.slide if slide is None else slide)
        if not -0.001 <= lift <= 0.22:
            raise Unsafe("lift out of range")
        self.motor(
            "drive", vx=float(np.sign(dx) * speed), vy=float(np.sign(dy) * speed), wz=0.0, n=n, lift=max(0.0, lift)
        )

    def reach(self):
        if not self.path:
            raise Unsafe("no collision-free grasp in range")
        choices = {f"{c['pitch']} {c['yaw']}": c for c in self.path}
        info = "\n".join(
            f"{k}   {round(1000 * c['wrist_xyz'][0])}   {c['joint_travel_rad']:.2f}" for k, c in choices.items()
        )
        key = self.ask(
            "grasp",
            self.context + "\nChoose tilted grasp angles in degrees for a narrow cabinet. "
            "Prefer a balanced oblique approach with moderate wrist insertion and joint travel. "
            "Options: pitch yaw wrist_depth_mm joint_travel_rad\n"
            + info
            + "\nReply only pitch and yaw separated by a space.",
            [*choices, "CANCEL"],
        )
        if key == "CANCEL":
            raise Unsafe("model declined IK")
        try:
            plan = self.motion.plan(choices[key])
        except ValueError as exc:
            raise Unsafe(str(exc)) from exc
        self.obs["grasp"] = choices[key]
        self.motor("move", q=plan.positions.tolist(), times=plan.timestamps.tolist(), grip=None)

    def execute(self, a):
        if a == "DOCK":
            if self.holding or self.inside or abs(self.pick[1]) > 0.39:
                raise Unsafe("unsafe to dock")
            reach = self.neutral[0]
            shift = self.pick[0] - reach
            if abs(shift) < 0.025 or abs(shift) > 0.34:
                raise Unsafe("no safe dock displacement")
            desired = abs(shift) * 1000 - 6
            d = self.quantity(
                "docking " + ("forward" if shift > 0 else "back"), [desired - 13, desired, desired + 12], desired
            )
            self.drive(dx=np.sign(shift) * d, slide=self.slide - self.pick[2] - 0.445)
        elif a == "REACH":
            self.reach()
        elif a == "CLOSE":
            if not self.open or not self.inside:
                raise Unsafe("fingers not open and aligned")
            self.motor("gripper", arm="left", opening=0.0, force=80, speed=35)
        elif a == "OPEN":
            if self.open or (self.holding and (not self.over or not -0.004 <= self.gap <= 0.014)):
                raise Unsafe("open only over a near support or to free empty fingers")
            self.motor("gripper", arm="left", opening=1.0, force=80, speed=35)
            if self.holding:
                self.release = self.part.copy()
                self.release[2] = self.table.xyz[2] + HEIGHT
        elif a == "RAISE":
            if self.slide < 0.015 or (self.holding and self.clearance < 0 and self.rise > 0.028):
                raise Unsafe("no safe headroom")
            mm = min(38, self.slide * 1000)
            self.drive(
                slide=self.slide - self.quantity("vertical clearance", [mm - 6, mm, min(self.slide * 1000, mm + 6)], mm)
            )
        elif a == "LOWER":
            if not self.over or self.gap < 0.009:
                raise Unsafe("no visible clear support below hand or already low")
            mm = self.gap * 1000 - 7
            self.drive(slide=self.slide + self.quantity("descent to low release height", [mm - 3, mm, mm + 3], mm))
        elif a in ("LEFT", "RIGHT", "BACK", "FORWARD"):
            if self.inside and not self.holding and self.release is None:
                raise Unsafe("open jaws straddle the workpiece")
            if self.holding and ((self.rise < 0.022 and not self.over) or (self.over and self.gap < 0.015)):
                raise Unsafe("insufficient clearance above fixtures")
            if a in ("LEFT", "RIGHT"):
                if self.clearance < 0.080 and not self.flanking:
                    raise Unsafe("gripper would hit the shelf uprights")
                sign = 1 if a == "LEFT" else -1
                gap = sign * self.delta[1] if self.goal else 0.0
                mm = np.clip(gap * 1000 if self.table else gap * 600, 40, 550) if gap > 0.02 else 180.0
                dist = self.quantity(a + " strafe toward free support or new view", [mm * 0.80, mm, mm * 1.08], mm)
                self.drive(dy=sign * dist)
            else:
                sign = 1 if a == "FORWARD" else -1
                if self.clearance < 0.08 and sign > 0 and not self.flanking:
                    raise Unsafe("cannot drive deeper into shelf")
                if sign < 0 and self.clearance < 0.08 and not self.flanking:
                    mm = np.clip(1000 * (0.14 - self.clearance), 40, 350)
                elif self.goal and self.delta[0] * sign > 0:
                    mm = np.clip(1000 * self.delta[0] * sign, 20, 180)
                else:
                    mm = 85
                dist = self.quantity(a + " drive", [mm * 0.88, mm, mm * 1.06], mm)
                if sign > 0 and not self.flanking and dist + 0.065 > self.clearance:
                    raise Unsafe("projected path crosses the rack")
                if sign > 0 and self.holding and self.camera_gap is not None and dist + 0.045 > self.camera_gap:
                    raise Unsafe("wrist camera too close to observed rail")
                self.drive(dx=sign * dist)
        elif a == "FINISH" and self.holding:
            raise Unsafe("still gripping the workpiece")
        elif a in ("STOP", "FINISH"):
            return False
        else:
            raise ValueError(a)
        return True

    def run(self):
        for i in range(self.args.steps):
            self.observe(i)
            a = self.action()
            self.obs["action"] = a
            try:
                if not self.execute(a):
                    self.obs["final"] = self.bridge.call("wait", n=17)
                    return
                self.rejected.clear()
            except Unsafe as e:
                print("REFUSED", a, str(e), flush=True)
                self.rejected[a] = self.obs["reject"] = str(e)
            finally:
                self.save()
        raise TimeoutError("action budget exhausted")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host")
    p.add_argument("--folder", required=True)
    p.add_argument("--dam-xml", default=os.getenv("DAM_XML"))
    p.add_argument("--endpoint", default="http://127.0.0.1:18187/v1")
    p.add_argument("--model", default="Fast-RUA-4B-SFT")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--timeout", type=float, default=900)
    args = p.parse_args()
    if not args.dam_xml or (args.out / "events.json").exists():
        p.error("supply DAM_XML and a fresh output directory")
    bridge = Bridge(args.host, args.folder)
    try:
        with httpx.Client(base_url=args.endpoint, trust_env=False) as client:
            Policy(args, bridge, client).run()
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
