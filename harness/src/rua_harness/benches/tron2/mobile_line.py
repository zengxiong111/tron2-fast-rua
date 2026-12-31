"""Python-policy trial for the Changchun cell. Isaac simulation only."""

import argparse
import base64
import json
from pathlib import Path

import cv2
import httpx
import numpy as np

from ...runtime.episode import Settings
from ...runtime.records import Records
from .angled_cabinet import _drive, _register_physx
from .cabinet import locate, rack_view
from .camera_options import camera_selection
from .changchun import Station
from .changchun_live import Live, mosaic, verdict, world
from .changchun_qr import decode
from .isaac_rpc import request
from .proxy import MobileRobot
from .session import Tron2Session

TASK = "Take the QR-labelled metal disc from the narrow rack to the scanner. Place it precisely, read the QR code and retreat."
API = """You are Fast-RUA. Write executable Python only. Each turn gets a fresh image (head above, both wrists below) and measured feedback. Issue one motion at a time. Do not invent functions. No imports. The host returns each call's result.
The following API is available. Arguments in quotes are names. Choose based on state and history.
robot.base.move_to(name) navigates to a calibrated station: 'view' gives a low head view of the five bays, 'home' returns from the low view, 'dock' parks at the measured part from home with fingers open, 'scanner' carries a raised disc clear of the rack to the calibrated QR reader and visually aligns it, 'exit' backs away after release and scan.
robot.find('head', slot=N) measures the disc ONLY at view. Count holders from LEFT starting at 1. Pick the raised disc with a label from the rack strip.
robot.goto('left', xyz=robot.measure(name), yaw=-35) moves gently along a line in the current torso frame. At dock 'entry' is outside the rack, 'hover' above the disc inside, 'grasp' the closing position. Do not cut across the rack lip.
robot.gripper('left','close') clamps the disc at grasp depth. robot.gripper('left','open') releases it on the table.
robot.lift.move_by(metres) raises a clamped disc vertically (0.044 m clearance stroke). robot.base.move_by(dx) withdraws horizontally from the rack, negative metres backwards (about -0.30 m to clear). robot.lift.move_to('table') lowers at the scanner.
robot.scan() reads the label once released. robot.state() returns current feedback. robot.finish() only after successful scan and measured exit.
"""


def require(ok, why):
    if not ok:
        raise ValueError(why)


def retry_grammar(rows, failures):
    """Suppress unchanged retries, never choose a motion on behalf of the model."""
    codes = [row["code"] for row in rows[-failures:]] if failures else []

    def tried(signature):
        return any(signature in code for code in codes)

    def choices(options):
        return "(" + " | ".join(map(json.dumps, options)) + ")"

    actions = [json.dumps(name) for name in ("finish()", "state()", "scan()") if not tried("robot." + name)]
    slots = [str(i) for i in range(1, 6) if not tried(f"slot={i})")]
    if slots:
        actions.append(json.dumps("find('head', slot=") + " " + choices(slots) + ' ")"')
    for names, prefix, suffix in (
        (("home", "view", "dock", "scanner", "exit"), "base.move_to('", json.dumps("')")),
        (("entry", "hover", "grasp"), "goto('left', xyz=robot.measure('", json.dumps("'), yaw=") + ' number ")"'),
        (("open", "close"), "gripper('left', '", json.dumps("')")),
    ):
        allowed = [k for k in names if not tried(repr(k))]
        if allowed:
            actions.append(f"{json.dumps(prefix)} {choices(allowed)} {suffix}")
    if not tried("robot.base.move_by("):
        actions.append('"base.move_by(" number ")"')
    if not tried("robot.lift.move_by("):
        actions.append('"lift.move_by(" number ")"')
    if not tried("robot.lift.move_to("):
        actions.append(json.dumps("lift.move_to('table')"))
    return 'root ::= ("result = ")? "robot." (' + " | ".join(actions) + ')\nnumber ::= "-"? [0-9]+ ("." [0-9]+)?\n'


class Cell:
    def __init__(self, robot, backend, cfg, path):
        self.robot, self.backend, self.cfg, self.path = robot, backend, cfg, path
        self.origin = np.array(robot.state().mobile["base_pose"][:3])
        self.status = dict(
            base="home",
            located=False,
            hand="open",
            arm="stowed",
            lifted=False,
            seated=False,
            released=False,
            code=None,
            done=False,
        )
        self.history = []
        self.events = []
        self.target = None
        self.busy = False

    def context(self):
        s = self.status
        if s["base"] == "view":
            return (
                "Low inspection pose, label localization complete. The only reachable station from here is home. Use base travel, no arm motion."
                if s["located"]
                else "Inspection pose. Need slot number from top strip."
            )
        if s["base"] == "home":
            return "Outside arm reach. The base can travel to " + ("dock" if s["located"] else "view") + "."
        if s["base"] == "dock":
            if s["lifted"]:
                return "Disc raised, still inside rack. Horizontal base clearance needed, dx about -0.304."
            if s["hand"] == "closed":
                return "Clamped. Need vertical clearance of 0.044 m to clear the support ring."
            return {
                "stowed": "Arm stowed. Only entry is reachable without crossing the cabinet lip. Use yaw -35.",
                "entry": "Aligned with rack opening. Hover is reachable with yaw -35.",
                "hover": "Hover complete. The measured point named grasp is the closing depth. Descend with yaw -35 before closing.",
                "grasp": "Fingers ready at grasp depth, still open.",
            }[s["arm"]]
        if s["base"] == "clear":
            return "Raised disc outside rack. Safe for base travel to scanner."
        if s["base"] == "scanner":
            if s["code"]:
                return "Read complete. Use robot.base.move_to('exit') to clear the station. move_by is for loaded rack withdrawal only."
            if s["released"]:
                return "Disc released. QR read pending."
            if s["seated"]:
                return "At table height. Safe to release."
            return "Aligned but still raised. Lower column to table before releasing."
        return "Measured retreat complete. The scan succeeded and the base is stopped. End this episode with robot.finish()."

    def methods(self):
        return {
            "base.move_to": self.navigate,
            "base.move_by": self.reverse,
            "lift.move_by": self.raise_by,
            "lift.move_to": self.lower,
            "goto": self.goto,
            "gripper": self.grip,
            "find": self.find,
            "measure": self.measure,
            "state": self.state,
            "scan": self.scan,
            "finish": self.finish,
        }

    def state(self):
        state = self.robot.state()
        return dict(
            self.status,
            contacts=state.left["contacts"],
            lift_m=round(state.mobile["lift_m"], 5),
            chassis=state.mobile["chassis_pose"],
            tcp=list(state.left.at),
        )

    def record(self, name):
        self.history.append(name)
        return self.state()

    def begin(self, name):
        require(not self.busy, "Only one motion per observation")
        self.busy = True
        event = dict(operation=name, step=self.backend._feedback["step_id"])
        self.events.append(event)
        return event

    def find(self, cam, slot):
        require(
            cam == "head" and type(slot) is int and 1 <= slot <= 5 and self.status["base"] == "view",
            "Inspect from view. Expected slot 1..5",
        )
        require(not self.status["located"], self.context())
        frame = self.backend.frames()["head"]
        rot, pos = world(self.backend._feedback["mobile"])
        surface = locate(frame, slot - 1, self.origin - pos, radius=self.cfg.diameter / 2)
        self.target = rot.apply(surface) + pos
        self.status["located"] = True
        self.record(f"found slot {slot}")
        return self.target.tolist()

    def position(self):
        require(self.target is not None, "measure a holder first")
        rot, pos = world(self.robot.state().mobile)
        return rot.inv().apply(self.target - pos)

    def navigate(self, name):
        s = self.status
        state = self.robot.state()
        event = self.begin(name)
        if name == "view":
            require(s["base"] == "home" and not s["located"], "view only from initial home")
            _drive(self.robot, event, vx=-0.1, lift=0.145, n=44)
        elif name == "home":
            require(s["base"] == "view" and s["located"], "find the disc at view before returning")
            _drive(self.robot, event, vx=0.1, lift=0.0, n=44)
        elif name == "dock":
            require(s["base"] == "home" and s["located"], "dock from home after localization")
            p = self.position()
            ticks = round((p[0] - 0.463) / 0.004)
            self.slide = float(-0.445 - p[2])
            require(25 <= ticks <= 50 and 0.044 <= self.slide <= 0.08, "dock outside workspace")
            _drive(self.robot, event, vx=0.1, lift=self.slide, n=int(ticks))
        elif name == "scanner":
            require(
                s["base"] == "clear" and s["lifted"] and state.left["contacts"] == 2,
                "withdraw loaded hand completely first",
            )
            _register_physx(
                self.robot,
                event,
                world,
                [self.cfg.x, self.cfg.y],
                self.offset,
                self.raised,
                self.optical,
                arm_trim=True,
            )
        elif name == "exit":
            from .mobile_departure import depart

            require(s["released"] and s["code"] and s["base"] == "scanner", "release and scan before retreat")
            require(not s.get("exit_started"), "departure already attempted, do not repeat motion")
            # Idempotent snapshot before retreat. Never reset the whole-run counters.
            event["pre_departure_profile"] = (request("steering_profile") or {}).get("steering_profile")
            s["exit_started"] = True
            event["result"] = depart(self.robot, settle=lambda: request("wait", n=10)["mobile"])
            require(event["result"]["retreat_ok"], str(event["result"]["reason"]))
            s["retreat_m"] = event["result"]["reverse_m"]
        else:
            raise ValueError("unknown station")
        s["base"] = name
        return self.record(name)

    def measure(self, name):
        require(self.status["base"] == "dock", self.context())
        p = self.position() + [-0.00737, 0.00516, -0.001]
        return (p + {"entry": [-0.158, 0, 0.012], "hover": [0, 0, 0.012], "grasp": [0, 0, 0]}[name]).tolist()

    def goto(self, arm, xyz, yaw=-35, pitch=0, roll=0, **kw):
        s = self.status
        require(arm == "left" and s["hand"] == "open" and s["base"] == "dock", "use open left hand at dock")
        require(-37 <= yaw <= -33 and pitch == roll == 0, "outside tested angled corridor")
        points = {k: self.measure(k) for k in ("entry", "hover", "grasp")}
        dest = min(points, key=lambda k: np.linalg.norm(np.array(points[k]) - xyz))
        require(np.linalg.norm(np.array(points[dest]) - xyz) < 0.001, "stale or unsafe target")
        require(
            s["arm"] in {"entry": ["stowed", "hover"], "hover": ["entry", "grasp"], "grasp": ["hover"]}[dest],
            self.context(),
        )
        require(
            not set(kw) - {"path", "gentle", "dry_run"} and kw.get("path", "line") == "line" and kw.get("gentle", True),
            "use gentle line",
        )
        dry = kw.get("dry_run", False)
        require(type(dry) is bool, "dry_run must be Boolean")
        if not dry:
            self.begin(dest)
        move = self.robot.goto(arm, xyz=xyz, pitch=pitch, yaw=yaw, roll=roll, path="line", gentle=True, dry_run=dry)
        if dry:
            return bool(move.reached)
        require(move.reached, str(move))
        s["arm"] = dest
        return self.record(dest)

    def grip(self, arm, opening, speed=35, force=None):
        s = self.status
        require(arm == "left" and opening in ("open", "close"), "left open/close only")
        closing = opening == "close"
        require(
            (s["arm"] == "grasp" and s["hand"] == "open" and not s["released"])
            if closing
            else (s["seated"] and s["hand"] == "closed"),
            "close only at grasp depth and open only after lowering",
        )
        self.begin(opening)
        self.robot.gripper(arm, opening, speed=speed, force=force if force is not None else (100 if closing else 80))
        left = self.robot.state().left
        require(
            left["contacts"] == 2 if closing else left["contacts"] == 0 and left["opening"] > 0.9,
            "grip feedback failed",
        )
        s.update(hand="closed" if closing else "open", released=not closing)
        return self.record(opening)

    def raise_by(self, metres):
        s = self.status
        state = self.robot.state()
        require(
            s["base"] == "dock" and not s["lifted"] and state.left["contacts"] == 2,
            "need bilateral grip before raising",
        )
        require(0.042 <= metres <= 0.045, "outside narrow shelf lift envelope")
        self.offset = self.position() - state.left.at
        self.raised = float(state.mobile["lift_m"] - metres)
        result = _drive(self.robot, self.begin("raise"), lift=self.raised, n=15)
        require(state.mobile["lift_m"] - result["lift_m"] > 0.02, "column travel insufficient")
        s["lifted"] = True
        return self.record("raised")

    def reverse(self, dx):
        s = self.status
        require(s["base"] == "dock", "move_by is only for rack withdrawal. " + self.context())
        require(
            s["lifted"] and -0.32 <= dx <= -0.29,
            "withdraw a lifted part backwards by 0.29 to 0.32 m",
        )
        event = self.begin("reverse")
        for speed, n in [(-0.06, 77), (-0.09, round((-dx - 0.1848) / 0.0036))]:
            require(self.robot.state().left["contacts"] == 2, "lost grip")
            _drive(self.robot, event, vx=speed, lift=self.raised, n=n)
        state = self.robot.state()
        rot, pos = world(state.mobile)
        require((rot.apply(state.left.at) + pos)[0] < 0.30, "hand still inside cabinet")
        s["base"] = "clear"
        return self.record("clear")

    def lower(self, name):
        s = self.status
        left = self.robot.state().left
        require(
            name == "table" and s["base"] == "scanner" and not s["seated"] and left["contacts"] == 2,
            "align the clamped disc with the scanner first",
        )
        lift = self.slide - 0.014 - float(np.clip(-0.456 - left.at[2], 0, 0.028))
        result = _drive(self.robot, self.begin("lower"), lift=lift, n=15)
        require(abs(result["lift_m"] - lift) < 0.01, "column missed table")
        s.update(seated=True, lifted=False)
        return self.record("lowered")

    def read(self):
        row = request("scan")
        raw = base64.b64decode(row.pop("scanner_png"), validate=True)
        qr = decode(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1])
        (self.path / f"reader-{row['step_id']}.png").write_bytes(raw)
        require(qr["matched"], "unreadable label")
        return qr

    def optical(self):
        return np.array([0.001, 0.004]) - 0.0009 * np.asarray(self.read()["xy_mm"])

    def scan(self):
        require(self.status["released"], "release before final scan")
        require(not self.status["code"], self.context())
        qr = self.read()
        self.status["code"] = qr["decoded"]
        self.record("scanned")
        return qr

    def finish(self):
        require(self.status["base"] == "exit" and self.status["code"], "scan and clear station first")
        feedback = self.state()
        require(feedback["released"] and feedback["contacts"] == 0, "check hand before ending")
        self.status["done"] = True
        self.history.append("finished")
        return dict(feedback, done=True)


def steering_ok(profile):
    """Require a measured, complete, unsaturated four-wheel motion profile."""
    if not profile or profile.get("samples", 0) <= 0:
        return False
    peaks = profile.get("peak_nm", [])
    return len(peaks) == 4 and all(0 <= p < 9.99 for p in peaks) and profile.get("near_limit_steps") == [0] * 4


def main():
    from .mobile_python import PythonLoop

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dam-xml", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--api-base", default="http://127.0.0.1:18248/v1")
    p.add_argument("--model", default="Fast-RUA-4B-SFT")
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    cfg = Station(upper_pitch=0.24, lower_pitch=0.20)
    with camera_selection("nominal"):
        backend = Live(dam_xml=args.dam_xml, cabinet=cfg)
    session = Tron2Session(backend, TASK)
    rec = Records(args.out, session.info, name="python")
    print(rec.dir, flush=True)
    report = {"success": False}
    try:
        session.open(Settings(), rec, lambda kind, image, caption: rec.frames(kind, {"all": image}))
        # Enable the profiled servo before any policy-driven motion.
        profile = request("steering_profile")["steering_profile"]
        report["profile_start"] = profile["start_step"]
        cell = Cell(MobileRobot(session.dispatch), backend, cfg, rec.dir)
        if args.resume:
            saved = json.loads((args.resume / "result.json").read_text())
            checkpoint = saved["checkpoint"]
            require(
                np.allclose(backend._feedback["q"], checkpoint["q"], atol=0.015)
                and np.allclose(backend._feedback["mobile"]["base_pose"], checkpoint["pose"], atol=0.004)
                and backend._feedback["step_id"] >= checkpoint["tick"],
                "scene changed since checkpoint",
            )
            cell.status.update(saved["status"])
            cell.history.extend(saved["history"])
            for key, value in checkpoint["values"].items():
                setattr(cell, key, np.array(value) if isinstance(value, list) else value)
            report["previous"] = str(args.resume)
        report.update(status=cell.status, events=cell.events, history=cell.history)
        with httpx.Client(base_url=args.api_base, trust_env=False) as client:
            loop = PythonLoop(client, args.model, rec.dir, methods=cell.methods())
            failures = 0
            for i in range(45):
                cell.busy = False
                backend._frames = None
                frames = backend.frames()
                rgb = mosaic(frames)
                prompt = TASK + "\n" + API + "\nMeasured: " + str(cell.state()) + "\nCompleted: " + str(cell.history)
                if cell.status["base"] == "view" and not cell.status["located"]:
                    crop = rack_view(frames["head"], cell.origin - world(backend._feedback["mobile"])[1])
                    rgb = np.vstack([cv2.resize(crop, (448, 110)), rgb])
                    prompt += "\nThe extra top strip shows the five holders. Count left to right. Measure the raised label holder."
                prompt += "\nSelect one API call based on the current robot state. Do not inspect state again, it is provided. Do not repeat completed calls. Write a short Python cell now."
                prompt += "\nOperating procedure for this fixture: inspect from view before measuring. After finding the labelled slot, return home then dock. Approach through entry, hover and grasp. Clamp, raise by 0.044 m, withdraw by -0.304 m, align at scanner, lower to table, release, scan, exit and finish. Select your own next call from current observations."
                if not cell.history:
                    prompt += (
                        "\nCurrently TOO FAR for measurement. Get the low observation pose by moving the base to view."
                    )
                prompt += "\n" + cell.context()
                prev = len(cell.history)
                print("Observation", backend.capture_tick, cell.history, flush=True)
                row = loop.step(
                    prompt,
                    rgb,
                    grammar=retry_grammar(loop.rows, failures),
                    max_tokens=100,
                    system="You operate a mobile robot in simulation. Output one Python call. Measurements must follow travel to view. Use current feedback to correct any errors.",
                )
                print(i, row["code"][:300], str(row["error"])[:180], flush=True)
                report["checkpoint"] = dict(
                    q=backend._feedback["q"],
                    pose=backend._feedback["mobile"]["base_pose"],
                    tick=backend._feedback["step_id"],
                    values={
                        k: v.tolist() if isinstance(v, np.ndarray) else v
                        for k, v in vars(cell).items()
                        if k in {"origin", "target", "offset", "slide", "raised"}
                    },
                )
                rec.write_json("result.json", report)
                if cell.status["done"] or (cell.status.get("exit_started") and cell.status["base"] != "exit"):
                    break
                failures = failures + 1 if len(cell.history) == prev else 0
                if failures >= 8:
                    break
        backend.driver.wait(15)
        reply = request("scan")
        (rec.dir / "scanner.png").write_bytes(base64.b64decode(reply.pop("scanner_png")))
        rec.write_json("scan.json", reply)
        report.update(verdict(cfg, reply))
        report["steering_profile"] = reply.get("steering_profile")
        report["steering_ok"] = (
            steering_ok(report["steering_profile"])
            and report["steering_profile"]["start_step"] == report["profile_start"]
            and report["steering_profile"]["samples"] == reply["step_id"] - report["profile_start"]
        )
        report["finish_acknowledged"] = bool(
            cell.status["done"]
            and loop.rows[-1]["error"] is None
            and any(
                call["method"] == "finish" and call.get("result", {}).get("done") for call in loop.rows[-1]["calls"]
            )
        )
        report["success"] = bool(report["success"] and report["finish_acknowledged"] and report["steering_ok"])
        print("Verdict", report["success"], report["offset_mm"], flush=True)
    finally:
        rec.write_json("result.json", report)
        session.close()
        rec.close()
    return int(not report["success"])


if __name__ == "__main__":
    raise SystemExit(main())
