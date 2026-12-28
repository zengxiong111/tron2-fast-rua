"""Open-guard fixture extraction with a DAM mobile base. Simulation only."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import httpx
import numpy as np
from tron2_sim.cabinet import Cabinet

from ...runtime.episode import Settings
from ...runtime.records import Records
from .agent import choose
from .camera_options import camera_option, camera_selection
from .dynamic import DynamicBackend
from .policy_tools import dispatch
from .proxy import MobileRobot
from .session import Tron2Session

FIND = "Which of these five cream rings contains a solid silver cylindrical metal puck? Count from left to right starting at 1. Reply with its number."
MENU = """Extract the metal puck from a cabinet with a mobile robot. Choose ONE next action.
CLOSE: at grasp depth, clamp the puck.
DESCEND: from above puck descend to grasp depth.
DOCK: approach the cabinet from the starting position and adjust lift column.
FINISH: end only when the puck is outside the cabinet.
INSERT: from the staged pose reach inside above puck.
LIFT: after CLOSE with both finger contacts raise puck clear of the ring.
STAGE: after docking rotate gripper outside the cabinet.
WITHDRAW: after lifting, reverse chassis with puck held.
ABORT: stop if grip failed.
Do not repeat completed actions. Reply with next action name only."""


def rack_view(frame, shift=(0, 0, 0)):
    """Bound the row using the calibrated optical pose and nominal fixture layout."""
    h, w = frame.rgb.shape[:2]
    uv = np.array([frame.to_pixel((np.array([0.63, y, -0.516]) + shift).tolist()) for y in (0.35, -0.35)])
    x0, x1 = sorted(np.rint(uv[:, 0]).astype(int))
    center = round(float(uv[:, 1].mean()))
    r = round(0.12 * (x1 - x0))
    if not (0 <= x0 < x1 <= w and 0 <= center - r < center + r <= h):
        raise ValueError("rack outside camera view")
    return cv2.resize(frame.rgb[center - r : center + r, x0:x1], (502, 122))


def locate(frame, slot, shift=(0, 0, 0), *, radius=None):
    """Fit the visible disk in the selected bin of a calibrated five-position rack."""
    d = frame.depth_m
    v, u = np.indices(d.shape)
    ray = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(frame.K).T
    T = frame.T_world_camera
    xyz = (ray * d[..., None]) @ T[:3, :3].T + T[:3, 3]
    x, y, z = (xyz - shift).transpose(2, 0, 1)
    mask = (abs(y - (2 - slot) * 0.14) < 0.056) & (x > 0.56) & (x < 0.70) & (z > -0.52) & (z < -0.465)
    if mask.sum() < 120:
        raise ValueError("no raised disk in selected bay")
    high = np.percentile(z[mask], 92)
    pts = xyz[mask & (abs(z - high) < 0.001)]
    if len(pts) < 100:
        raise ValueError("not enough planar samples")
    center = (pts.max(0) + pts.min(0)) / 2
    if radius is not None:
        # The rail can occlude the rear half of the top. Use its visible front rim.
        center[0] = pts[:, 0].min() + radius
    return center


def _score(cfg, final, trace):
    x, y, z = final["red_block_m"]
    tail = [r for r in trace if r["step_id"] >= final["step_id"] - 500] + [final]
    held = all(min(r["left"]["pad_forces_n"]) > 0 for r in tail)
    margin = cfg.front - x - cfg.diameter / 2
    return dict(
        success=held and margin > 0.01 and z > cfg.center[2] + 0.02,
        held=held,
        clearance_m=margin,
        final_m=[x, y, z],
        rise_m=z - cfg.center[2],
    )


def _standard(robot, decide, turns, target, world, p, backend):
    n = round((p[0] - 0.478 - 0.007) / 0.004)
    slide = float(np.clip(-0.445 - p[2], 0, 0.08))
    if not 25 <= n <= 50:
        raise ValueError("outside docking range")
    history = []
    state = "starting position"
    for _ in range(12):
        arm = robot.state().left
        contacts = arm["contacts"]
        obs = robot.image("head" if not history else "left_wrist")
        prompt = f"{MENU}\nCompleted: {', '.join(history) or 'none'}\nCurrent position: {state}. Finger contacts: {contacts}.\nNext action:"
        name = decide(
            prompt,
            cv2.resize(obs, (224, 168)),
            ["ABORT", "CLOSE", "DESCEND", "DOCK", "FINISH", "INSERT", "LIFT", "STAGE", "WITHDRAW"],
        )
        if name == "FINISH":
            break
        if name in history or name == "ABORT":
            raise ValueError("policy stopped or repeated")
        # Contact can change while the policy is choosing an action.
        if name in ("LIFT", "WITHDRAW") and robot.state().left["contacts"] != 2:
            raise ValueError("missing bilateral contact")
        if name in ("DOCK", "WITHDRAW"):
            if (name == "DOCK" and history) or (name == "WITHDRAW" and "LIFT" not in history):
                raise ValueError("invalid chassis motion")
            kwargs = dict(
                vx=0.10 if name == "DOCK" else -0.09, vy=0, wz=0, lift=slide, n=int(n) if name == "DOCK" else 61
            )
            turns[-1]["call"] = dict(tool="drive", args=kwargs)
            result = robot.drive(**kwargs)
            if max(map(abs, result["wheels_rad_s"])) > 0.1:
                raise ValueError("brake failed")
            state = "docked" if name == "DOCK" else "outside cabinet"
        else:
            if "DOCK" not in history:
                raise ValueError("not docked")
            rot, offset = world(robot.state().mobile)
            x, y, z = rot.inv().apply(target - offset)
            y += 0.009
            poses = {
                "STAGE": ([0.32, y, z + 0.050], "staged pose"),
                "INSERT": ([x, y, z + 0.050], "above puck"),
                "DESCEND": ([x, y, z + 0.005], "grasp depth"),
                "LIFT": ([x, y, z + getattr(backend, "lift_offset_m", 0.050)], "lifted clear of ring"),
            }
            if name == "CLOSE":
                call = dict(tool="gripper", args=dict(arm="left", opening="close", force=80, speed=35))
                state = "grasp depth, close commanded"
            else:
                pos, state = poses[name]
                call = dict(
                    tool="goto",
                    args=dict(arm="left", xyz=pos, pitch=60, yaw=-90, roll=0, path="line", gentle=True),
                )
            turns[-1]["call"] = call
            result = dispatch(robot, json.dumps(call)).result
            if not result.get("ok", True):
                turns[-1].update(result=result, step=backend._feedback["step_id"])
                raise RuntimeError(f"motion failed: {result}")
        turns[-1].update(result=result, step=backend._feedback["step_id"])
        history.append(name)
    else:
        raise RuntimeError("turn budget")


def run(args, *, backend_factory=DynamicBackend, score=_score, record_name="cabinet", fixture=None, after_release=None):
    cfg = fixture or Cabinet(
        diameter=args.diameter / 1000,
        mass=args.mass / 1000,
        friction=args.friction,
        height=args.height / 1000,
        side_table=getattr(args, "angled", False),
    )
    backend = backend_factory(dam_xml=args.dam_xml, cabinet=cfg)
    session = Tron2Session(
        backend,
        "Place the cabinet puck on the side table" if cfg.side_table else "Extract silver puck from open cabinet",
    )
    rec = Records(args.out, session.info, name=record_name)
    turns = []
    report = dict(success=False, scene=asdict(cfg), model=args.model)
    print(rec.dir, flush=True)
    try:
        session.open(Settings(), rec, lambda kind, image, caption: rec.frames(kind, {"all": image}))
        robot = MobileRobot(session.dispatch)
        deadline = time.monotonic() + 420
        with httpx.Client(base_url=args.api_base, trust_env=False) as client:

            def decide(prompt, rgb, options):
                return choose(client, args.model, rec, turns, prompt, rgb, options, deadline)

            shift = np.zeros(3)
            if getattr(args, "scout", False):
                origin = np.array(robot.state().mobile["base_pose"][:3])
                scout_lift = 0.145 if getattr(args, "narrow", False) else 0.07
                report["scout"] = robot.drive(-0.10, 0, 0, scout_lift, 44)
                shift = origin - np.array(report["scout"]["base_pose"][:3])
            frame = backend.frames()["head"]
            # Match the image's base pose, even if the chassis settles during inference.
            start = backend._feedback["mobile"]
            rec.frames("start", {"head": frame.rgb})
            slot = int(decide(FIND, rack_view(frame, shift), list("12345"))) - 1
            disc = getattr(args, "narrow", False) and cfg.profile == "disc"
            p = locate(frame, slot, shift, radius=cfg.diameter / 2 if disc else None)
            turns[-1].update(surface=p.tolist())

            def world(s):
                from scipy.spatial.transform import Rotation

                pose = s["base_pose"]
                return Rotation.from_quat(np.roll(pose[3:], -1)), np.array(pose[:3])

            rot, offset = world(start)
            target = rot.apply(p) + offset
            if getattr(args, "scout", False):
                report["return"] = robot.drive(0.1, 0, 0, 0, 44)
                rot, offset = world(report["return"])
                p = rot.inv().apply(target - offset)
            if getattr(args, "angled", False):
                from .angled_cabinet import control

                settings = dict(zip(("pitch", "yaw", "roll", "dx", "dy", "dz", "lift_m"), args.approach))
                if getattr(args, "hover_m", 0):
                    settings["hover_m"] = args.hover_m
                    if getattr(args, "entry_m", 0):
                        settings["entry_m"] = args.entry_m
                if getattr(args, "narrow", False):
                    settings["narrow"] = True
                    if cfg.task == "scan" and cfg.profile == "disc":
                        settings["scan_xy"] = [cfg.x, cfg.y]
                report["approach"] = settings
                control(robot, decide, turns, target, world, **settings)
                if after_release is not None:
                    report["exit_moves"] = after_release(robot)
            else:
                _standard(robot, decide, turns, target, world, p, backend)
        backend.driver.wait(15)
        backend.close()
        report.update(score(cfg, backend._feedback, backend.driver.trace))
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
    return report["success"]


def main(argv=None, *, backend_factory=DynamicBackend, score=_score, record_name="cabinet", scene=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dam-xml", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results") / record_name)
    parser.add_argument("--api-base", default="http://127.0.0.1:18187/v1")
    parser.add_argument("--model", default="Fast-RUA-4B-SFT")
    cfg = scene or Cabinet()
    for key, unit in (("diameter", "mm"), ("height", "mm"), ("mass", "grams"), ("friction", None)):
        value = getattr(cfg, key) * (1000 if unit else 1)
        parser.add_argument(f"--{key}", type=float, default=value, choices=[value] if scene else None, help=unit)
    if scene is not None:
        parser.add_argument("--angled", action="store_true", help="Tilted approach and column-assisted lift")
        parser.add_argument(
            "--approach",
            type=float,
            nargs=7,
            metavar=("PITCH", "YAW", "ROLL", "DX", "DY", "DZ", "LIFT"),
            default=(50.0, -55.0, 0.0, -0.005162, 0.007372, 0.002, 0.034),
            help="Degrees and metres, for --angled",
        )
    camera_option(parser)
    args = parser.parse_args(argv)
    with camera_selection(args.camera_bundle):
        return 0 if run(args, backend_factory=backend_factory, score=score, record_name=record_name) else 1


if __name__ == "__main__":
    raise SystemExit(main())
