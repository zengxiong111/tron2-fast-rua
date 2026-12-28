"""Rebuild the single visual request offline, then check each recorded skill invocation."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import httpx
import numpy as np

from .native_grounded import GRAMMAR, parse_plan, query, sha, validate_click
from .native_io import CAMERAS, validate_feedback
from .native_single_task import TASK
from .native_visual import find_metal_top


def exposure(root, index):
    prefix = f"frames/{index:03d}"
    row = json.loads((root / (prefix + ".json")).read_text())
    validate_feedback(row)
    names, images, frames = [], [], {}
    for camera in CAMERAS:
        stem = prefix + "-" + camera
        names.append(stem + ".jpg")
        images.append((root / names[-1]).read_bytes())
        with np.load(root / (stem + ".npz"), allow_pickle=False) as archive:
            rgb, depth, k, transform = (archive[key] for key in ("rgb", "depth", "K", "T"))
            if archive["step_id"].item() != row["step_id"] or rgb.shape[:2] != depth.shape:
                raise ValueError(f"out-of-sync exposure {stem}")
        decoded = cv2.imdecode(np.frombuffer(images[-1], np.uint8), cv2.IMREAD_COLOR)
        if decoded is None or not np.array_equal(decoded[..., ::-1], rgb):
            raise ValueError(f"changed image {stem}")
        frames[camera] = rgb, depth, k, transform
    return row, names, images, frames


def verify(root):
    config, events, end = [json.loads((root / (n + ".json")).read_text()) for n in ("protocol", "events", "end")]
    if (
        config["task"] != TASK
        or not config["task_first"]
        or tuple(config["cameras"]) != CAMERAS
        or config["grammar"] != GRAMMAR
        or config["temperature"] != 0.0
        or end["calls"] != 1
    ):
        raise ValueError("unexpected protocol")
    if not events or len(events) > config["max_commands"] + 1:
        raise ValueError("invalid rollout length")
    cursor = commands = rejects = 0
    last = -1
    for i in range(len(events) + 1):
        row, names, images, frames = exposure(root, i)
        if row["step_id"] <= last:
            raise ValueError("stale frame")
        last = row["step_id"]
        if i == len(events):
            break
        event = events[i]
        if (event["frame"], event["step_id"], event["images"]) != (i, last, names):
            raise ValueError("frame mismatch")
        if i == 0:
            if event["input_sha256"] != [sha(b) for b in images]:
                raise ValueError("input hash mismatch")
            payload = query(config["model"], images, config["seed"])
            wire = httpx.Request("POST", "http://offline.invalid/", json=payload).content
            if sha(wire) != event["request_sha256"]:
                raise ValueError("request digest mismatch")
            response = event["response"]
            choice = response["choices"][0]
            if config["model"] != response["model"] or choice["finish_reason"] != "stop":
                raise ValueError("invalid model response")
            try:
                action, intents = parse_plan(
                    choice["message"]["content"], named_destinations=config.get("named_destinations", False)
                )
            except ValueError as exc:
                if event.get("reject") != str(exc) or event["checks"] or len(events) != 1 or "command" in event:
                    raise
                rejects += 1
                continue
            if (action, intents) != (event["action"], event["intents"]):
                raise ValueError("changed model decision")
        elif {"request_sha256", "response", "action", "intents"} & event.keys():
            raise ValueError("unexpected extra decision")
        top = find_metal_top(frames)
        if event["visual"] != (json.loads(json.dumps(asdict(top))) if top else None):
            raise ValueError("changed RGB-D detection")
        if i == 0:
            try:
                click = validate_click(action, frames, top)
            except ValueError as exc:
                if event.get("reject") != str(exc) or event["checks"] or len(events) != 1 or "command" in event:
                    raise
                rejects += 1
                continue
            if json.loads(json.dumps(click)) != event["click"]:
                raise ValueError("changed click")
        if "reject" in event:
            rejects += 1
            if i != len(events) - 1:
                raise ValueError("continued after refusal")
        checks = event["checks"]
        for j, check in enumerate(checks):
            if cursor >= len(intents) or (check["index"], check["intent"]) != (cursor, intents[cursor]):
                raise ValueError("intent was added, skipped or reordered")
            if check["info"]["step_id"] != last or check["info"]["intent"] != check["intent"]:
                raise ValueError("incorrect feedback context")
            if j < len(checks) - 1 or (i == len(events) - 1 and end["reason"] == "plan_complete"):
                cursor += 1
        if "command" in event:
            if not checks or "feedback" not in event or i == len(events) - 1:
                raise ValueError("unconfirmed actuation")
            validate_feedback(event["feedback"])
            if event["feedback"]["step_id"] <= last:
                raise ValueError("stale motor feedback")
            last = event["feedback"]["step_id"]
            commands += 1
        elif i != len(events) - 1 or "feedback" in event:
            raise ValueError("unexpected command gap")
    if (end["final_step"], end["commands"], end["completed_intents"], end["rejected"]) != (
        last,
        commands,
        cursor,
        rejects,
    ):
        raise ValueError("inconsistent episode summary")
    if end["reason"] == "plan_complete" and (rejects or cursor != len(intents)):
        raise ValueError("incomplete execution")
    return dict(requests_verified=1, jpeg_inputs=3, exposures=len(events) + 1, **end)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(verify(parser.parse_args().root), indent=2))
