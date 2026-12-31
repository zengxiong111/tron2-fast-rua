"""Run the 1 kg scan task in live Isaac Sim, using native RGB-D and the OEM arm guest."""

import argparse
import base64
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
from tron2_sim.observation import RGBDFrame

from ...runtime.episode import Settings
from ...runtime.records import Records
from .agent import choose
from .angled_cabinet import _drive, control
from .cabinet import locate, rack_view
from .camera_options import camera_selection
from .changchun import ProfileBackend, Station, withdraw
from .isaac_cabinet import _PhysXDriver
from .isaac_rpc import request
from .native_io import CAMERAS, decode
from .proxy import MobileRobot
from .session import Tron2Session
from .vision import camera_capture

FIND = (
    "Which of the five cream holders contains a raised metal disc with a QR label? "
    "Count from left to right starting at 1. Reply with its number only."
)


def world(mobile):
    x = mobile["base_pose"]
    return Rotation.from_quat(np.roll(x[3:], -1)), np.array(x[:3])


def exposure(row, feedback):
    """Unproject Isaac distance_to_image_plane in the base at the same tick."""
    if set(row["frames"]) != set(CAMERAS) or row["step_id"] != feedback["step_id"]:
        raise ValueError("missing or stale Isaac exposure")
    transform = np.eye(4)
    rot, pos = world(feedback["mobile"])
    transform[:3, :3] = rot.as_matrix()
    transform[:3, 3] = pos
    frames = {}
    for name, raw in row["frames"].items():
        rgb = cv2.cvtColor(decode(raw["rgb"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        depth = decode(raw["depth"], cv2.IMREAD_UNCHANGED)
        if depth.dtype != np.uint16 or depth.shape != rgb.shape[:2] or depth.shape != (raw["h"], raw["w"]):
            raise ValueError("inconsistent RGB-D")
        k = np.asarray(raw["K"], dtype=float)
        if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError("invalid camera calibration")
        frame = RGBDFrame(rgb, depth.astype(float) / 1000, k, np.asarray(raw["T"]), feedback["sim_time_s"])
        frames[name] = frame.in_base(transform)
    return transform, frames


class Live(ProfileBackend):
    mobile = True

    def __init__(self, *, dam_xml, cabinet):
        self.driver = _PhysXDriver(dam_xml, cabinet)
        self._start_driver(15000)
        self.records = None

    def record_cameras(self, rec):
        super().record_cameras(rec)
        self.records = rec

    def frames(self):
        # Use the capture's own measured state. The server advances between RPCs.
        if self._frames is None:
            row = request("capture", names=list(CAMERAS))
            self.driver._pending = {k: v for k, v in row.items() if k != "frames"}
            self._observe()
            tick = self._feedback["step_id"]
            transform, frames = exposure(row, self._feedback)
            if self.records is not None:
                obs = SimpleNamespace(step_id=tick, sim_time_s=self._feedback["sim_time_s"])
                self.records.event(camera_capture(self.step, obs, transform, frames))
                for name, frame in frames.items():
                    stem = self.records.dir / "frames" / f"{tick:06d}-{name}"
                    cv2.imwrite(str(stem) + ".png", frame.rgb[:, :, ::-1])
                    np.savez_compressed(
                        str(stem) + ".npz",
                        K=frame.K,
                        T_base_camera=frame.T_world_camera,
                        depth_mm=np.rint(frame.depth_m * 1000).astype(np.uint16),
                    )
            self._frames = frames
            self.capture_tick = tick
        return self._frames


def mosaic(frames):
    def rgb(key, w):
        return cv2.resize(frames[key].rgb, (w, w * 3 // 4), interpolation=cv2.INTER_AREA)

    return np.vstack([rgb("head", 448), np.hstack([rgb("left_wrist", 224), rgb("right_wrist", 224)])])


def verdict(cfg, reply):
    score = reply["score"]
    qr = reply["qr"]
    decoded = qr.get("decoded")
    matched = bool(decoded and decoded == qr.get("expected") and qr["matched"])
    error = float(np.linalg.norm(np.asarray(reply["puck"][:2]) - [cfg.x, cfg.y]) * 1000)
    passed = bool(
        score["success"]
        and "left" in score["extracted_by"]
        and score["settled_s"] >= 0.5
        and reply["contacts"][0] == 0
        and reply["openings"][0] > 0.9
        and error < 5
        and matched
    )
    return dict(success=passed, physx=score, qr=qr, offset_mm=error, final_step=reply["step_id"])


def recenter(robot, decide, rec, cfg, raised_retry):
    """After a handoff, use the observed label to request one seated re-centering pass."""
    from .changchun_qr import decode as read_label

    raw = base64.b64decode(request("scan")["scanner_png"], validate=True)
    (rec.dir / "before.png").write_bytes(raw)
    rgb = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    code = read_label(rgb)
    if not code["matched"] or code["offset_mm"] > 12:
        raise ValueError("unregistered or distant item")
    correction = np.asarray(code["xy_mm"]) / 1000
    prompt = (
        f"The scan label reads correctly but after release its offset is {code['offset_mm']:.2f} mm. "
        "The permitted placement error is below 5 mm. RECENTER: return with open jaws, "
        "gently center the seated disc on the scanner axis and withdraw. "
        "FINISH: accept an aligned label. ABORT: stop if unsafe. Choose one."
    )
    action = decide(prompt, rgb, ["RECENTER", "FINISH", "ABORT"])
    if action == "ABORT":
        raise ValueError("policy stopped")
    if action != "RECENTER" or code["offset_mm"] < 5:
        return []
    turn = {}
    state = robot.state()
    if raised_retry:
        rot, pos = world(state.mobile)
        current = rot.apply(state.left.at) + pos
        if (
            state.left["opening"] < 0.98
            or np.linalg.norm(current[:2] - [cfg.x, cfg.y]) > 0.004
            or not 0.757 < current[2] < 0.780
        ):
            raise ValueError("not at registered open hover")
        if current[2] > 0.768 and state.left["contacts"] == 1:
            return nudge(robot, correction)
        return seat(robot, turn, state.mobile["lift_m"] - 0.009)
    if state.left["contacts"] or state.left["opening"] < 0.98 or state.mobile["lift_m"] > 0.005:
        raise ValueError("not clear for return")
    rot, pos = world(state.mobile)
    goal = np.array([cfg.x, cfg.y, 0.807])
    reach = rot.inv().apply(goal - pos)[0]
    if reach > 0.46:
        _drive(robot, turn, vx=0.12, lift=0, n=int(np.clip(round((reach - 0.410) / 0.0048), 1, 60)))
    rot, pos = world(robot.state().mobile)
    # Let the pads close across the measured error. Keep the part supported.
    yaw = np.degrees(np.arctan2(-correction[0], correction[1]))
    yaw = (yaw + 90) % 180 - 90 - rot.as_euler("xyz", degrees=True)[2]
    for angle in [yaw, -12, -20, -28, -35]:
        args = dict(
            arm="left",
            xyz=rot.inv().apply(goal - pos).tolist(),
            pitch=0,
            yaw=float(angle),
            roll=0,
            path="line",
            gentle=True,
        )
        if robot.goto(**args, dry_run=True).reached:
            break
    else:
        raise ValueError("no clearance for re-centering")
    print("HOVER", args, flush=True)
    move = robot.goto(**args)
    if not move.reached:
        raise ValueError(str(move))
    rot, pos = world(robot.state().mobile)
    point = rot.apply(robot.state().left.at) + pos
    print("ARRIVAL", point, flush=True)
    if np.linalg.norm(point[:2] - goal[:2]) > 0.003:
        raise ValueError("hand outside fine positioning range")
    return seat(robot, turn, float(point[2] - 0.772))


def nudge(robot, correction):
    # A fully opened finger still bears against the offset disc.
    # Translate along the measured residual, then re-open the clearance.
    state = robot.state()
    rot, _ = world(state.mobile)
    delta = rot.inv().apply([-correction[0], -correction[1], 0]) * 1.3
    start = np.array(state.left.at)
    for target in (start + delta, start):
        move = robot.goto(arm="left", xyz=target.tolist(), path="line", gentle=True)
        print("NUDGE", move, flush=True)
        if not move.reached:
            raise ValueError("nudge pose not reached")
    return withdraw(robot)


def seat(robot, turn, lift):
    _drive(robot, turn, lift=lift, n=12)
    robot.gripper("left", "close", force=52, speed=24)
    robot.gripper("left", "open", force=65, speed=24)
    state = robot.state()
    if state.left["contacts"] == 1 and state.left["opening"] > 0.98:
        from .changchun_qr import decode as read_label

        raw = base64.b64decode(request("scan")["scanner_png"], validate=True)
        qr = read_label(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1])
        if qr["matched"] and 5 < qr["offset_mm"] < 10:
            return turn["segments"] + nudge(robot, np.array(qr["xy_mm"]) / 1000)
    return turn["segments"] + withdraw(robot)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dam-xml", type=Path, required=True)
    p.add_argument("--api-base", default="http://127.0.0.1:18187/v1")
    p.add_argument("--model", default="Fast-RUA-4B-SFT")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--raised-retry", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--recenter", action="store_true")
    p.add_argument(
        "--check-retreat",
        action="store_true",
        help="Correct short reverse travel after the scan handoff (simulation only)",
    )
    args = p.parse_args(argv)
    if args.recenter and args.check_retreat:
        p.error("--check-retreat applies only to the main handoff")
    if args.raised_retry and not args.recenter:
        p.error("--raised-retry requires --recenter")
    os.environ.setdefault("TRON2_ISAAC_DIR", "tron2-full/cc-live")
    cfg = Station(upper_pitch=0.24, lower_pitch=0.20)
    with camera_selection("nominal"):
        backend = Live(dam_xml=args.dam_xml, cabinet=cfg)
    session = Tron2Session(backend, "Move the labeled metal disc onto the scanning station.")
    rec = Records(args.out, session.info, name="live")
    report = dict(success=False, scene=asdict(cfg), model=args.model, engine="Isaac Sim PhysX", renderer="Isaac RTX")
    turns = []
    history = []
    print(rec.dir, flush=True)
    try:
        session.open(Settings(), rec, lambda kind, image, caption: rec.frames(kind, {"all": image}))
        robot = MobileRobot(session.dispatch)
        deadline = time.monotonic() + 2400
        with httpx.Client(base_url=args.api_base, trust_env=False) as client:

            def decide(prompt, rgb, options):
                if prompt != FIND:
                    prompt = (
                        "Views: head above, left and right wrists below. The side table is the QR scanning station. "
                        "The puck carries a QR label.\n" + prompt
                    )
                    rgb = mosaic(backend.frames())
                choice = choose(client, args.model, rec, turns, prompt, rgb, options, deadline)
                turns[-1]["exposure_step_id"] = backend.capture_tick
                rec.write_json("transcript.json", turns)
                return choice

            if args.recenter:
                report["recenter"] = recenter(robot, decide, rec, cfg, args.raised_retry)
            else:
                if args.resume:
                    previous = json.loads((args.resume / "result.json").read_text())
                    final = json.loads((args.resume / "final.json").read_text())
                    if final["step_id"] > backend._feedback["step_id"] or not np.allclose(
                        final["q"], backend._feedback["q"], atol=0.015
                    ):
                        raise ValueError("cannot resume a different or advanced plant")
                    history = list(previous.get("history", []))
                    history.extend(
                        t["action"]
                        for t in json.loads((args.resume / "transcript.json").read_text())
                        if "action_step" in t
                    )
                    report.update(previous=str(args.resume.resolve()), history=history)
                if args.resume and "target" in previous:
                    target = np.array(previous["target"])
                else:
                    if args.resume:
                        if history or "scout_shift" not in previous:
                            raise ValueError("missing prior visual target or scout position")
                        shift = np.array(previous["scout_shift"])
                    else:
                        origin = np.array(robot.state().mobile["base_pose"][:3])
                        report["scout"] = robot.drive(-0.10, 0, 0, 0.145, 44)
                        shift = origin - np.array(report["scout"]["base_pose"][:3])
                    report["scout_shift"] = shift.tolist()
                    frame = backend.frames()["head"]
                    rot, pos = world(backend._feedback["mobile"])
                    slot = int(decide(FIND, rack_view(frame, shift), list("12345"))) - 1
                    surface = locate(frame, slot, shift, radius=cfg.diameter / 2)
                    target = rot.apply(surface) + pos
                    turns[-1].update(surface=surface.tolist())
                    report["return"] = robot.drive(0.1, 0, 0, 0, 44)
                report["target"] = target.tolist()
                print("VISION", target, flush=True)
                settings = dict(
                    pitch=0.0,
                    yaw=-35.0,
                    roll=0.0,
                    dx=-0.00737,
                    dy=0.00516,
                    dz=-0.001,
                    lift_m=0.044,
                    hover_m=0.012,
                    entry_m=0.158,
                    narrow=True,
                    scan_xy=[cfg.x, cfg.y],
                    physx=True,
                )
                report["approach"] = settings

                def scanner():
                    from .changchun_qr import decode as read_label

                    row = request("scan")
                    raw = base64.b64decode(row["scanner_png"], validate=True)
                    (rec.dir / f"register-{row['step_id']}.png").write_bytes(raw)
                    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    qr = read_label(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    if not qr["matched"]:
                        raise ValueError("cannot register scanner label")
                    # Approximate projection scale for a label carried 33 mm above the table.
                    # Loaded fingers pulled the part toward -Y when opening in
                    # the commissioning trial. Aim slightly upstream of the axis.
                    return np.array([0.001, 0.004]) - np.asarray(qr["xy_mm"]) * 0.0009

                control(robot, decide, turns, target, world, resume_history=history, scanner=scanner, **settings)
                report["exit_moves"] = withdraw(robot, correct=args.check_retreat)
                from .chassis_feedback import audit as audit_retreat

                report["retreat"] = audit_retreat(report)
        backend.driver.wait(15)
        backend._observe()
        reply = request("scan")
        rec.write_json("scan.json", {k: v for k, v in reply.items() if k != "scanner_png"})
        (rec.dir / "scanner.png").write_bytes(base64.b64decode(reply["scanner_png"], validate=True))
        report.update(verdict(cfg, reply))
        report["handoff_ok"] = report["success"]
        if args.check_retreat:
            report["success"] = report["handoff_ok"] and report["retreat"]["retreat_ok"]
        print(report, flush=True)
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        try:
            session.close()
        finally:
            rec.write_json("final.json", backend._feedback)
            rec.write_json("trace.json", backend.driver.trace)
            rec.write_json("transcript.json", turns)
            rec.write_json("result.json", dict(report, motions=backend.motions))
            rec.close()
    return int(not report["success"])


if __name__ == "__main__":
    raise SystemExit(main())
