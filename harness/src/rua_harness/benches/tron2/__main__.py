"""Run a TRON2 simulation episode on Linux, or a fixed offline check on macOS/Linux."""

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
    mode.add_argument("--smoke", action="store_true", help="fixed simulation checks without the model or Python worker")
    mode.add_argument("--script", type=Path, help="run a file of # %%%% cells in the Linux worker")
    mode.add_argument("--api-base", default="http://127.0.0.1:48710/v1")
    parser.add_argument("--root", type=Path, help="DACH_TRON2A asset folder (default TRON2_OEM_ROOT)")
    parser.add_argument("--out", type=Path, default=Path("output/fast_rua/tron2_sim"))
    parser.add_argument("--instruction", default=DEFAULT_TASK)
    parser.add_argument("--prompt", choices=("tron2",), default="tron2", help="simulated six-chapter interface")
    parser.add_argument("--model", default="fast-rua-qwen27b")
    parser.add_argument("--sam3-url", default="")
    parser.add_argument("--max-steps", type=int, default=15000)
    parser.add_argument("--max-turns", type=int, default=36)
    parser.add_argument("--budget-s", type=float, default=600)
    parser.add_argument("--images-max", type=int, choices=(12, 20), default=20)
    args = parser.parse_args(argv)
    if not args.smoke and sys.platform != "linux":
        parser.error("Python cells require Linux with Landlock and seccomp. Use --smoke for fixed offline checks.")
    if args.smoke and args.sam3_url:
        parser.error("--smoke is offline and cannot use --sam3-url")
    if min(args.max_steps, args.max_turns, args.budget_s) <= 0 or not math.isfinite(args.budget_s):
        parser.error("budgets must be positive and finite")

    try:
        from .backend import Backend

        backend = Backend(args.root, step_limit=args.max_steps)
    except ModuleNotFoundError as exc:
        parser.error(f"{exc}. Install harness/requirements-tron2.txt and use the matching tron2-mani-sim checkout.")
    except FileNotFoundError as exc:
        parser.error(f"{exc}. Set TRON2_OEM_ROOT or --root to the prepared DACH_TRON2A directory.")
    session = Tron2Session(backend, args.instruction)
    if args.smoke:
        print(smoke(session, args.out) / "result.json")
        return 0
    if urlsplit(args.api_base).hostname in ("127.0.0.1", "localhost", "::1"):
        os.environ.setdefault("OPENAI_API_KEY", "local")
    settings = Settings(
        script=str(args.script or ""),
        api_base=args.api_base,
        api_key_file="",
        model=args.model,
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
    episode.run()
    record = episode.rec.dir / "result.json"
    print(record)
    result = json.loads(record.read_text())
    if result["errors"] or result["end"] not in ("finish", "episode_over"):
        return 1
    if args.script:
        cells = record.parent / "cells.jsonl"
        if not cells.is_file() or any(json.loads(row)["error"] for row in cells.read_text().splitlines()):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
