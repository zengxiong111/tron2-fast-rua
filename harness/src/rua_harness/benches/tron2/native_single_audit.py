"""Offline integrity check for a single-task run. No model or simulator connection."""

import argparse
import hashlib
import json
from pathlib import Path

import httpx
import numpy as np

from .native_io import CAMERAS, validate_feedback
from .native_single_task import GRAMMAR, TASK, parse_action, request_body


def verify(root):
    def load(name):
        return json.loads((root / name).read_text())

    config, events, end = (load(name + ".json") for name in ("protocol", "events", "end"))
    if config["task"] != TASK or tuple(config["cameras"]) != CAMERAS or config["grammar"] not in (None, GRAMMAR):
        raise ValueError("unknown task, cameras or decoder")
    if not events or len(events) != end["calls"] or len(events) > config["max_actions"]:
        raise ValueError("invalid episode length")
    samples = []
    last_step = -1
    for i in range(len(events) + 1):
        stem = f"frames/{i:03d}"
        row = load(stem + ".json")
        validate_feedback(row)
        if row["step_id"] <= last_step:
            raise ValueError(f"stale observation {i}")
        last_step = row["step_id"]
        paths = [f"{stem}-{name}.jpg" for name in CAMERAS]
        images = [(root / path).read_bytes() for path in paths]
        for name in CAMERAS:
            with np.load(root / f"{stem}-{name}.npz", allow_pickle=False) as frame:
                if frame["step_id"].item() != last_step or frame["rgb"].shape[:2] != frame["depth"].shape:
                    raise ValueError(f"unsynchronized camera {name} at step {last_step}")
        if i == len(events):
            break
        event = events[i]
        start = max(0, i - config["history"])
        if (
            event["step_id"] != last_step
            or event["prompt"] != TASK
            or event["images"] != paths
            or event["history_start"] != start
        ):
            raise ValueError(f"unexpected model input at turn {i}")
        if [hashlib.sha256(b).hexdigest() for b in images] != event["input_sha256"]:
            raise ValueError(f"changed JPEG at turn {i}")
        payload = request_body(
            config["model"],
            samples[start:] + [(images, None)],
            free=config["grammar"] is None,
            temperature=config["temperature"],
            seed=config["seed"] + i,
            task_first=config.get("task_first", False),
        )
        wire = httpx.Request("POST", "http://offline.invalid/", json=payload).content
        if hashlib.sha256(wire).hexdigest() != event["request_sha256"]:
            raise ValueError(f"request digest mismatch at turn {i}")
        answer = event["response"]["choices"][0]["message"]["content"]
        if "action" in event:
            if parse_action(answer) != event["action"]:
                raise ValueError(f"changed response at turn {i}")
        if "command" in event:
            if "action" not in event or "reject" in event or "feedback" not in event:
                raise ValueError(f"unconfirmed command at turn {i}")
            validate_feedback(event["feedback"])
            if event["feedback"]["step_id"] <= last_step:
                raise ValueError(f"stale motion feedback at turn {i}")
            last_step = event["feedback"]["step_id"]
        samples.append((images, answer))
    if last_step != end["final_step"] or sum("feedback" in e for e in events) != end["commands"]:
        raise ValueError("inconsistent final state")
    return {"requests_verified": len(events), "jpeg_inputs": len(events) * len(CAMERAS), **end}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(verify(parser.parse_args().root), indent=2))
