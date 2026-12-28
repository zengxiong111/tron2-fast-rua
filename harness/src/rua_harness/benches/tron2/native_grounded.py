"""Single-request visual grounding and semantic execution in a live Isaac rollout.

The VLM gets the unannotated sensor JPEGs once. It must name both referents,
point at the workpiece in the head view, and write its own list of actions.
The controller never runs a default plan or uses scene state to repair a miss.
"""

import argparse
import hashlib
import json
import os
import re
from dataclasses import asdict
from pathlib import Path

import httpx
import numpy as np

from .native_io import CAMERAS, Bridge
from .native_single_task import TASK, dump, request_body
from .native_vision import unproject
from .native_visual import find_metal_top

# Free string fields. No action vocabulary, order, examples or scene-dependent constraints.
GRAMMAR = r'''root ::= "{\"object\":" name ",\"head_point_2d\":[" coord "," coord "],\"destination\":" name ",\"robot_actions\":[" name ("," name)* "]}"
coord ::= "0" | [1-9] [0-9]? [0-9]? | "1000"
name ::= "\"" [a-zA-Z0-9_ -]+ "\""'''


def query(model, images, seed=42):
    body = request_body(model, [(images, None)], free=True, task_first=True, seed=seed)
    body["grammar"] = GRAMMAR
    return body


def sha(data):
    return hashlib.sha256(data).hexdigest()


# A deliberately small, fail-closed language for the *returned* actions. These
# patterns are never part of the request. An unrecognised step cancels the
# entire plan before any actuator is commanded. One phrase maps to one skill.
_PART = r"(?:the )?(?:metal )?(?:workpiece|part|disk|disc|puck)"
_FROM = r"(?: (?:out of|from|in) (?:the )?(?:cabinet|(?:lower )?shelf))?"
_TABLE = r"(?:the )?(?:wooden |wood )?table"
_PRIMITIVES = {
    "locate": rf"(?:locate|identify|find) {_PART}{_FROM}",
    "approach": rf"(?:approach|reach for|move to) {_PART}{_FROM}",
    "grasp": rf"(?:grip|grasp|pick up|pick|take)(?: {_PART}{_FROM})?",
    "lift": rf"(?:raise|lift)(?: {_PART})?",
    "extract": rf"(?:withdraw|extract|remove|pull out)(?: {_PART}{_FROM})?",
    "transport": rf"(?:move|bring|carry|transfer|transport)(?: {_PART}| it)?{_FROM} (?:to|over|above|towards) {_TABLE}",
    "place": rf"(?:place|put|set)(?: {_PART}| it| down)?(?: (?:on|onto) {_TABLE})?",
    "release": rf"release(?: {_PART}| it)?(?: on {_TABLE})?",
    "finish": r"(?:finish|done)",
}


def normalize(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 160:
        raise ValueError("expected short text")
    return " ".join(value.lower().replace("_", " ").split())


def parse_plan(answer, *, named_destinations=True):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate field")
        return dict(pairs)

    data = json.loads(answer, object_pairs_hook=unique)
    if not isinstance(data, dict) or set(data) != {"object", "destination", "head_point_2d", "robot_actions"}:
        raise ValueError("unexpected fields")
    if not re.fullmatch(_PART, normalize(data["object"])) or not re.fullmatch(_TABLE, normalize(data["destination"])):
        raise ValueError("unknown referent")
    xy = data["head_point_2d"]
    if not isinstance(xy, list) or len(xy) != 2 or any(type(i) is not int or not 0 <= i <= 1000 for i in xy):
        raise ValueError("invalid head coordinates")
    phrases = data["robot_actions"]
    if not isinstance(phrases, list) or not 1 <= len(phrases) <= 12:
        raise ValueError("expected an action list")
    intents = []
    for phrase in phrases:
        text = normalize(phrase)
        matches = [key for key, pattern in _PRIMITIVES.items() if re.fullmatch(pattern, text)]
        if len(matches) != 1:
            raise ValueError(f"unsupported action: {phrase}")
        # A named placement has a destination. Bare placement and release are local.
        if named_destinations and matches[0] == "place" and text.endswith(" table"):
            intents.append("place_at")
        else:
            intents.append(matches[0])
    return dict(camera="head", x1000=xy[0], y1000=xy[1]), intents


def validate_click(action, frames, top):
    """Require the requested ray to hit the measured plateau, never a nearby fixture."""
    if top is None:
        raise ValueError("no unambiguous metal surface")
    _, depth, k, transform = frames[action["camera"]]
    h, w = depth.shape
    uv = (action["x1000"] * (w - 1) / 1000, action["y1000"] * (h - 1) / 1000)
    xyz = unproject(uv, depth, k, transform)
    delta = np.subtract(xyz, top.world)
    if not np.isfinite(delta).all() or np.linalg.norm(delta[:2]) > 0.030 or abs(delta[2]) > 0.0025:
        raise ValueError("model point is not on the measured top")
    return dict(pixel=uv, world=xyz, refinement_m=float(np.linalg.norm(delta)))


def infer(root, event, config, client):
    images = [(root / name).read_bytes() for name in event["images"]]
    event["input_sha256"] = [sha(b) for b in images]
    body = query(config["model"], images, config["seed"])
    request = client.build_request("POST", "chat/completions", json=body, timeout=180)
    event["request_sha256"] = sha(request.content)
    reply = client.send(request)
    reply.raise_for_status()
    event["response"] = reply.json()
    choice = event["response"]["choices"][0]
    answer = choice["message"]["content"]
    print("Fast-RUA", answer, flush=True)
    if not isinstance(answer, str) or choice.get("finish_reason") != "stop":
        raise ValueError("incomplete answer")
    event["action"], event["intents"] = parse_plan(answer)
    return event["intents"]


def run(args, bridge, client, skills):
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    config = dict(
        task=TASK,
        task_first=True,
        named_destinations=True,
        cameras=CAMERAS,
        model=args.model,
        seed=args.seed,
        grammar=GRAMMAR,
        max_commands=args.steps,
        temperature=0.0,
    )
    dump(root / "protocol.json", config)
    events = []
    cursor = 0
    reason = "command_budget"
    for i in range(args.steps + 1):
        row, frames = bridge.capture(root / "frames", i)
        skills.motion.update(row, frames=frames)
        event = dict(
            frame=i, step_id=row["step_id"], images=[f"frames/{i:03d}-{cam}.jpg" for cam in CAMERAS], checks=[]
        )
        events.append(event)
        try:
            if i == 0:
                intents = infer(root, event, config, client)
            top = find_metal_top(frames)
            event["visual"] = asdict(top) if top is not None else None
            if i == 0:
                event["click"] = validate_click(event["action"], frames, top)
                print("Verified point", event["click"], "RGB-D centre", event["visual"], flush=True)
            while cursor < len(intents):
                intent = intents[cursor]
                try:
                    cmd = skills.command(intent, row, frames, top)
                finally:
                    event["checks"].append(dict(index=cursor, intent=intent, info=skills.info))
                if cmd is not None:
                    break
                cursor += 1
            if cursor == len(intents):
                reason = "plan_complete"
                break
            if i == args.steps:
                break
            event["command"] = cmd
            dump(root / "events.json", events)
            print(
                i,
                row["step_id"],
                intent,
                cmd["op"],
                skills.info.get("drive_m", ""),
                skills.info.get("grasp", ""),
                flush=True,
            )
            event["feedback"] = bridge.call(**cmd)
            if event["feedback"].get("motion", {}).get("reached") is False:
                raise ValueError("controller did not reach target")
        except ValueError as error:
            event["reject"] = str(error)
            print("REFUSED", error, flush=True)
            reason = "refused"
            break
        finally:
            dump(root / "events.json", events)
    # Always grant the same settling window. Completion is scored independently.
    bridge.call("wait", n=25)
    final, _ = bridge.capture(root / "frames", len(events))
    result = dict(
        reason=reason,
        calls=1,
        commands=sum("feedback" in e for e in events),
        completed_intents=cursor,
        rejected=sum("reject" in e for e in events),
        final_step=final["step_id"],
    )
    dump(root / "end.json", result)
    print(json.dumps(result), flush=True)
    return result


def main():
    from .native_motion import NativeMotion
    from .native_skills import Skills

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host")
    parser.add_argument("--folder", required=True)
    parser.add_argument("--dam-xml", default=os.getenv("DAM_XML"))
    parser.add_argument("--endpoint", default="http://127.0.0.1:18187/v1")
    parser.add_argument("--model", default="Fast-RUA-4B-SFT")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.dam_xml or args.out.exists() or not 1 <= args.steps <= 100:
        parser.error("supply DAM_XML, a fresh output path and a command limit in [1, 100]")
    skills = Skills(NativeMotion(args.dam_xml))
    bridge = Bridge(args.host, args.folder)
    try:
        with httpx.Client(base_url=args.endpoint, trust_env=False) as client:
            run(args, bridge, client, skills)
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
