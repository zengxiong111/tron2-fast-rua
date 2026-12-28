"""One task sentence, native RGB observations and a scene-independent motor interface."""

import argparse
import base64
import hashlib
import json
import os
import time
from pathlib import Path

import httpx

from .native_io import CAMERAS, Bridge

TASK = "Take the metal workpiece out of the cabinet and place it on the wooden table."

# Only the decoder sees this fixed wire format. No available-action query,
# observed measurements, or task-dependent choices enter the grammar.
DELTA = {"forward_mm": "signed", "left_mm": "signed", "up_mm": "signed"}
ANGLES = {"pitch_deg": "signed", "yaw_deg": "signed", "roll_deg": "signed"}
FIELDS = {
    "arm": {"arm": "side", **DELTA, **ANGLES},
    "base": DELTA,
    "finish": {},
    "gripper": {"arm": "side", "opening_pct": "percent"},
    "pixel": {
        "arm": "side",
        "camera": "camera",
        "x1000": "pixel",
        "y1000": "pixel",
        "offset_z_mm": "signed",
        **ANGLES,
    },
    "stop": {},
}
ENUMS = {"side": ("left", "right"), "camera": CAMERAS}


def motor_grammar():
    rules = []
    for op, fields in FIELDS.items():
        tokens = [json.dumps('{"op":' + json.dumps(op))]
        for name, typ in fields.items():
            tokens.extend((json.dumps(',"' + name + '":'), typ))
        rules.append(" ".join([*tokens, '"}"']))
    lines = ["root ::= " + " | ".join(rules)]
    for name, values in ENUMS.items():
        lines.append(name + " ::= " + " | ".join(json.dumps(json.dumps(v)) for v in values))
    lines.extend(
        [
            'signed ::= "-"? integer',
            'integer ::= "0" | [1-9] [0-9]? [0-9]?',
            'pixel ::= integer | "1000"',
            'percent ::= "0" | [1-9] [0-9]? | "100"',
        ]
    )
    return "\n".join(lines)


GRAMMAR = motor_grammar()


def parse_action(text):
    """Never evaluate code, repair guesses, or fill in missing parameters."""

    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate key")
        return dict(pairs)

    action = json.loads(text, object_pairs_hook=unique)
    if not isinstance(action, dict) or not isinstance(action.get("op"), str) or action["op"] not in FIELDS:
        raise ValueError("unknown operation")
    fields = FIELDS[action["op"]]
    if action.keys() != fields.keys() | {"op"}:
        raise ValueError("wrong fields")
    for name, typ in fields.items():
        value = action[name]
        if typ in ENUMS:
            if value not in ENUMS[typ]:
                raise ValueError("bad " + name)
        else:
            low, high = {"signed": (-999, 999), "percent": (0, 100), "pixel": (0, 1000)}[typ]
            if type(value) is not int or not low <= value <= high:
                raise ValueError("bad " + name)
    return action


def request_body(model, samples, *, free=False, temperature=0.0, seed=0, task_first=False, task=TASK):
    """One user sentence in the entire context. Subsequent inputs are images only."""
    messages = []
    for i, (images, answer) in enumerate(samples):
        if len(images) != len(CAMERAS):
            raise ValueError("need all three cameras")
        content = [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
            for b in images
        ]
        if i == 0:
            content.insert(0 if task_first else len(content), {"type": "text", "text": task})
        messages.append({"role": "user", "content": content})
        if answer is not None:
            messages.append({"role": "assistant", "content": answer})
    payload = dict(
        model=model,
        messages=messages,
        temperature=temperature,
        seed=seed,
        max_tokens=384 if free else 128,
        chat_template_kwargs={"enable_thinking": False},
    )
    if not free:
        payload["grammar"] = GRAMMAR
    return payload


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run(args, bridge, client, servo):
    root = args.out
    task_first = getattr(args, "task_first", False)
    root.mkdir(parents=True, exist_ok=False)
    dump(
        root / "protocol.json",
        {
            "task": TASK,
            "task_first": task_first,
            "model": args.model,
            "cameras": CAMERAS,
            "grammar": None if args.free else GRAMMAR,
            "max_actions": args.steps,
            "history": args.history,
            "temperature": args.temperature,
            "seed": args.seed,
            "timeout_s": args.timeout,
            "enable_thinking": False,
            "max_tokens": 384 if args.free else 128,
        },
    )
    events, history = [], []
    deadline = time.monotonic() + args.timeout
    reason = "step_budget"
    for i in range(args.steps):
        row, frames = bridge.capture(root / "frames", i)
        servo.motion.update(row, frames=frames)
        names = [f"frames/{i:03d}-{cam}.jpg" for cam in CAMERAS]
        images = [(root / f).read_bytes() for f in names]
        samples = history + [(images, None)]
        body = request_body(
            args.model, samples, free=args.free, temperature=args.temperature, seed=args.seed + i, task_first=task_first
        )
        event = dict(
            step_id=row["step_id"],
            images=names,
            prompt=TASK,
            input_sha256=[hashlib.sha256(b).hexdigest() for b in images],
            history_start=i - len(history),
            seed=body["seed"],
        )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            reason = "time_budget"
            break
        events.append(event)
        try:
            request = client.build_request("POST", "chat/completions", json=body, timeout=min(180, remaining))
            event["request_sha256"] = hashlib.sha256(request.content).hexdigest()
            response = client.send(request)
            response.raise_for_status()
            event["response"] = response.json()
            choice = event["response"]["choices"][0]
            answer = choice["message"]["content"]
            print(i + 1, row["step_id"], answer, flush=True)
            if not isinstance(answer, str) or choice.get("finish_reason") != "stop":
                reason = "incomplete_response"
                break
            try:
                action = parse_action(answer)
            except ValueError as error:
                event["reject"] = str(error)
                reason = "no_motor_command"
                break
            event["action"] = action
            if action["op"] in ("stop", "finish"):
                reason = action["op"]
                break
            history = (history + [(images, answer)])[-args.history :] if args.history else []
            try:
                cmd = servo.command(action, row, frames)
            except ValueError as error:
                event["reject"] = str(error)
                print("REFUSED", error, flush=True)
            else:
                event["command"] = cmd
                dump(root / "events.json", events)
                event["feedback"] = bridge.call(**cmd)
                print("MOTOR", cmd["op"], event["feedback"]["step_id"], flush=True)
        finally:
            dump(root / "events.json", events)
    # Settle and record a final exposure even on a refused or early terminal response.
    # No score goes back to the model.
    bridge.call("wait", n=17)
    final, _ = bridge.capture(root / "frames", len(events))
    result = dict(
        reason=reason,
        calls=len(events),
        commands=sum("feedback" in e for e in events),
        rejected=sum("reject" in e for e in events),
        final_step=final["step_id"],
    )
    dump(root / "end.json", result)
    print(json.dumps(result), flush=True)
    return result


def main():
    from .native_servo import Servo

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host")
    p.add_argument("--folder", required=True)
    p.add_argument("--dam-xml", default=os.getenv("DAM_XML"))
    p.add_argument("--endpoint", default="http://127.0.0.1:18187/v1")
    p.add_argument("--model", default="Fast-RUA-4B-SFT")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--history", type=int, default=11, help="Previous native RGB triples and unmodified model replies")
    p.add_argument(
        "--task-first", action="store_true", help="Place the same single sentence before the first three images"
    )
    p.add_argument("--free", action="store_true", help="Disable even the fixed decoder grammar")
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if not args.dam_xml or args.out.exists():
        p.error("supply DAM_XML and a fresh output path")
    if args.steps < 1 or args.timeout <= 0 or args.history < 0 or not 0 <= args.temperature <= 2:
        p.error("invalid budget, history or temperature")
    servo = Servo(args.dam_xml)
    bridge = Bridge(args.host, args.folder)
    try:
        with httpx.Client(base_url=args.endpoint, trust_env=False) as client:
            run(args, bridge, client, servo)
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
