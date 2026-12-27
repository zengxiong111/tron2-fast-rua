"""Run TRON2 model or baseline episodes on macOS/Linux. Python cells require Linux."""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from ...runtime.episode import Settings
from ...runtime.records import Records
from .camera_options import camera_option, camera_selection
from .proxy import Robot
from .session import Tron2Episode, Tron2Session

DEFAULT_TASK = (
    "Inspect the two colored blocks. Locate them in base_Link, then preview a reachable "
    "approach using dry_run=True. Report what you verified."
)


def smoke(session, out):
    """Fixed calls only. No model, external code, controller or camera service."""
    rec = Records(out, session.info, name="tron2_smoke")
    try:
        session.open(Settings(), rec, lambda kind, image, caption: rec.frames(kind, {"all": image}))
        robot = Robot(session.dispatch)
        first = robot.state()
        rec.frames("start", session.frames())
        robot.look("all", tile=True)
        for cam in session.host.cams:
            model = robot.camera(cam)
            if robot.image(cam).shape != (model.height, model.width, 3):
                raise RuntimeError(f"image size mismatch for {cam}")
        # Locate the two static markers from RGB alone, then check their depth and projection.
        image = robot.image("head").astype(int)
        points = {}
        for color, channel in (("red", 0), ("blue", 2)):
            contrast = image[..., channel] - image[..., [1, 2 - channel]].max(axis=2)
            pixels = np.argwhere(contrast > 100)
            if not len(pixels):
                raise RuntimeError(f"{color} marker not visible")
            y, x = np.median(pixels, axis=0).astype(int)
            spot = robot.to_world("head", (int(x), int(y)))
            px = robot.to_pixel(spot.xyz) if spot.xyz is not None else None
            if px is None or math.dist(px, (x, y)) > 1:
                raise RuntimeError(f"inconsistent head camera projection for {color}")
            points[color] = spot.xyz
        preview = robot.goto("left", by=(0, 0, 0.01), dry_run=True)
        if (
            not preview.dry_run
            or not preview.reached
            or session.step != first.step
            or robot.state().left.joints != first.left.joints
        ):
            raise RuntimeError(f"expected a feasible, motionless preview, got {preview}")
        closed = robot.gripper("left", "close")
        rec.frames("closed", session.frames())
        opened = robot.gripper("left", "open")
        if not closed.opening < opened.opening or session.step != first.step + 24:
            raise RuntimeError("incorrect gripper feedback or action cost")
        # Use only the observed block surfaces. The 100 mm standoff keeps
        # the approach separate from contact and from the pickup benchmark.
        approaches = {}
        for arm, color, yaw in (("left", "red", -90), ("right", "blue", 90)):
            target = np.array(points[color]) + [0.0, 0.0, 0.10]
            options = dict(pitch=90, yaw=yaw, roll=0)
            check = robot.goto(arm, target, **options, dry_run=True)
            if not check.ok:
                raise RuntimeError(f"unreachable rehearsal above {color}: {check}")
            move = robot.goto(arm, target, **options)
            if not move.ok or math.dist(robot.state()[arm].at, target) > 0.001:
                raise RuntimeError(f"missed {color} approach")
            approaches[arm] = vars(move)
        rec.frames("hover", session.frames())
        home = robot.home()
        if not home.ok or any(robot.state()[arm].joints != first[arm].joints for arm in approaches):
            raise RuntimeError("failed to restore Prepare")
        rec.frames("end", session.frames())
        rec.write_json(
            "result.json",
            dict(
                session.report(None),
                **session.verdict,
                smoke_passed=True,
                cameras=list(session.frames()),
                preview=str(preview),
                block_surface_m=points,
                closed=vars(closed),
                opened=vars(opened),
                approaches=approaches,
                home=vars(home),
            ),
        )
        return rec.dir
    finally:
        rec.close()
        session.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    parser.add_argument(
        "--open-gripper", action="store_true", help="negative control for --pickup, keep the fingers open"
    )
    parser.add_argument(
        "--dynamic", action="store_true", help="use the Arm VM and a free cube for model/script episodes"
    )
    parser.add_argument("--runtime", type=Path, help="prepared Mani-Sim runtime directory for dynamic episodes")
    mode.add_argument(
        "--pickup", action="store_true", help="run the fixed RGB-D pickup with the Arm VM and dynamic grippers"
    )
    mode.add_argument(
        "--pick-place", action="store_true", help="after pickup, carry the cube 8 cm along +Y, release and retreat"
    )
    mode.add_argument("--smoke", action="store_true", help="fixed simulation checks without the model or Python worker")
    mode.add_argument("--script", type=Path, help="run a file of # %%%% cells in the Linux worker")
    mode.add_argument(
        "--agent", action="store_true", help="model-driven dynamic pick and place via constrained actions"
    )
    parser.add_argument("--api-base")
    parser.add_argument("--root", type=Path, help="DACH_TRON2A asset folder (default TRON2_OEM_ROOT)")
    parser.add_argument("--out", type=Path, default=Path("output/fast_rua/tron2_sim"))
    parser.add_argument("--instruction")
    parser.add_argument("--prompt", choices=("tron2",), default="tron2", help="simulated six-chapter interface")
    parser.add_argument("--mirror", action="store_true", help="mirror DAM cube layout for right-hand transfer")
    parser.add_argument("--dam-xml", type=Path, help="DAM_TRON2A/xml/robot.xml for mobile --agent")
    parser.add_argument("--model")
    parser.add_argument("--sam3-url", default="")
    parser.add_argument("--max-steps", type=int, default=15000)
    parser.add_argument("--max-turns", type=int, default=36)
    parser.add_argument("--budget-s", type=float, default=600)
    parser.add_argument("--images-max", type=int, choices=(12, 20), default=20)
    camera_option(parser)
    args = parser.parse_args(argv)
    if args.mirror and not args.dam_xml:
        parser.error("--mirror requires --dam-xml")
    if args.dam_xml and not args.agent:
        parser.error("--dam-xml requires --agent")
    if args.open_gripper and not args.pickup:
        parser.error("--open-gripper requires --pickup")
    if args.smoke and args.dynamic:
        parser.error("use --pickup for a fixed controller run or --smoke for a kinematic preview")
    fixed = args.smoke or args.pickup or args.pick_place
    dynamic = args.agent or args.dynamic or args.pickup or args.pick_place
    if args.api_base and (fixed or args.script):
        parser.error("--api-base requires a model episode")
    if args.agent and (args.instruction or args.sam3_url):
        parser.error("--agent uses the scored red cube task and native RGB-D only")
    if not fixed and not args.agent and sys.platform != "linux":
        parser.error(
            "Python cells require Linux with Landlock and seccomp. Use --smoke or --pickup for a fixed policy."
        )
    if fixed and args.sam3_url:
        parser.error("fixed tests cannot use --sam3-url")
    if min(args.max_steps, args.max_turns, args.budget_s) <= 0 or not math.isfinite(args.budget_s):
        parser.error("budgets must be positive and finite")

    try:
        with camera_selection(args.camera_bundle):
            if dynamic:
                from .dynamic import DynamicBackend
                from .pickup import TASK, pickup

                backend = DynamicBackend(
                    args.root, runtime=args.runtime, step_limit=args.max_steps, dam_xml=args.dam_xml, mirror=args.mirror
                )
                task = TASK + (
                    " Then move it 8 cm along +Y, set it down and retreat." if args.pick_place or args.agent else ""
                )
                if args.mirror:
                    task = task.replace("left gripper", "right gripper").replace("+Y", "-Y")
            else:
                from .backend import Backend

                backend = Backend(args.root, step_limit=args.max_steps)
                task = DEFAULT_TASK
    except ModuleNotFoundError as exc:
        parser.error(f"{exc}. Install harness/requirements-tron2.txt and use the matching tron2-mani-sim checkout.")
    except FileNotFoundError as exc:
        parser.error(f"{exc}. Check --root for DACH_TRON2A and --runtime for the prepared guest.")
    session = Tron2Session(backend, args.instruction or task)
    if args.agent:
        from .agent import run_agent

        folder, passed = run_agent(
            session,
            args.out,
            args.api_base or "http://127.0.0.1:18187/v1",
            args.model or "Fast-RUA-4B-SFT",
            args.max_turns,
            args.budget_s,
        )
        print(folder / "result.json")
        return 0 if passed else 1
    if args.pickup or args.pick_place:
        folder, passed = pickup(session, args.out, open_gripper=args.open_gripper, place=args.pick_place)
        print(folder / "result.json")
        return 0 if passed else 1
    if args.smoke:
        print(smoke(session, args.out) / "result.json")
        return 0
    api_base = args.api_base or "http://127.0.0.1:48710/v1"
    if urlsplit(api_base).hostname in ("127.0.0.1", "localhost", "::1"):
        os.environ.setdefault("OPENAI_API_KEY", "local")
    settings = Settings(
        script=str(args.script or ""),
        api_base=api_base,
        api_key_file="",
        model=args.model or "fast-rua-qwen27b",
        max_tokens=4096,
        stream=False,
        ladder=False,
        max_turns=args.max_turns,
        budget_s=args.budget_s,
        images_max=args.images_max,
        images_low=14 if args.images_max == 20 else 8,
        sam3_url=args.sam3_url,
    )
    episode = Tron2Episode(session, settings, args.out)
    try:
        episode.run()
    finally:
        if dynamic:
            backend.close()
            episode.rec.write_json("trace.json", backend.driver.trace)
            episode.rec.write_json("motions.json", backend.motions)
    record = episode.rec.dir / "result.json"
    print(record)
    result = json.loads(record.read_text())
    if result["errors"] or result["end"] not in ("finish", "episode_over"):
        return 1
    if dynamic and not result["success"]:
        return 1
    if args.script:
        cells = record.parent / "cells.jsonl"
        if not cells.is_file() or any(json.loads(row)["error"] for row in cells.read_text().splitlines()):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
