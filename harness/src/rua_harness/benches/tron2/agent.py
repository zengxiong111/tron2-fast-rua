"""Bounded vision/action policy for the OEM simulation. No Python from the model."""

import base64
import json
import math
import time

import cv2
import httpx
import numpy as np

from ...runtime.episode import Settings
from ...runtime.records import Records
from .judge import evaluate
from .policy_tools import dispatch
from .proxy import MobileRobot, Robot

VISION = "Look at the two cubes on the table. Which one is RED, the left or right cube in the photo? Reply only with left or right."
MENU = """You control a left robot gripper. Choose ONE next action for this task.
APPROACH: move from start to hover over source with open jaws.
CLOSE: close open fingers on cube at source bottom after descent.
DESCEND: from source hover descend to grasp height with open jaws.
FINISH: end only after retreat with empty gripper.
LIFT: only with BOTH contacts after CLOSE, raise cube to source hover.
LOWER: with cube at destination hover gently lower to destination bottom.
RELEASE: open jaws at destination bottom.
RETREAT: after release move up to destination hover.
TRANSPORT: carry held cube horizontally from source hover to destination hover.
Do not repeat completed actions. Answer with the next action name only."""


def candidates(rgb):
    """Propose both vivid objects without consulting hue or depth."""
    _, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(((s > 170) & (v > 90)).astype(np.uint8))
    points = []
    for i in range(1, len(stats)):
        if stats[i, -1] >= 80:
            y, x = np.median(np.argwhere(labels == i), axis=0).astype(int)
            points.append((int(x), int(y)))
    if len(points) != 2:
        raise ValueError(f"expected two foreground objects, found {len(points)}")
    return sorted(points)


def actions(surface, hand="left"):
    sign = 1 if hand == "left" else -1
    x, y, z = surface

    def move(dy, dz, gentle=True):
        return dict(
            tool="goto",
            args=dict(
                arm=hand, xyz=[x, y + sign * dy, z + dz], pitch=90, yaw=-90 * sign, roll=0, path="line", gentle=gentle
            ),
        )

    return dict(
        APPROACH=move(0, 0.1, False),
        DESCEND=move(0, -0.005),
        CLOSE=dict(tool="gripper", args=dict(arm=hand, opening="close")),
        LIFT=move(0, 0.1),
        TRANSPORT=move(0.08, 0.1),
        LOWER=move(0.08, -0.002),
        RELEASE=dict(tool="gripper", args=dict(arm=hand, opening="open")),
        RETREAT=move(0.08, 0.1, False),
        FINISH=dict(tool="finish", args=dict(status="done", summary="Finished")),
    )


def choose(client, model, rec, turns, prompt, rgb, options, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("episode budget expired")
    png = cv2.imencode(".png", rgb[:, :, ::-1])[1].tobytes()
    path = f"pictures/{len(turns):03d}.png"
    (rec.dir / path).write_bytes(png)
    uri = "data:image/png;base64," + base64.b64encode(png).decode()
    grammar = "root ::= " + " | ".join(map(json.dumps, options))
    row = dict(prompt=prompt, image=path, grammar=grammar)
    turns.append(row)
    content = [dict(type="image_url", image_url=dict(url=uri)), dict(type="text", text=prompt)]
    response = client.post(
        "chat/completions",
        timeout=min(remaining, 90),
        json=dict(
            model=model,
            temperature=0,
            seed=0,
            max_tokens=16,
            grammar=grammar,
            chat_template_kwargs=dict(enable_thinking=False),
            messages=[dict(role="user", content=content)],
        ),
    )
    reply = response.raise_for_status().json()
    row["response"] = reply
    choice = reply["choices"][0]
    name = choice["message"]["content"].strip()
    print(len(turns), name, flush=True)
    if choice["finish_reason"] != "stop" or name not in options:
        raise ValueError("invalid policy output")
    if time.monotonic() >= deadline:
        raise TimeoutError("late policy output")
    row["action"] = name
    return name


def dock(robot, client, model, rec, turns, deadline):
    rgb = robot.image("head")
    points = candidates(rgb)
    xyz = [robot.to_world("head", xy).xyz for xy in points]
    if any(p is None for p in xyz):
        raise ValueError("missing docking depth")
    x, _, z = np.mean(xyz, axis=0)
    prompt = (
        f"Drive a mobile robot to a workbench. The cubes are {x * 100:.0f} cm ahead. "
        "The desired distance is 47 cm. FORWARD reduces distance. BACKWARD increases distance. "
        "STOP if within 2 cm of desired distance. Which driving direction? Answer one word."
    )
    name = choose(
        client, model, rec, turns, prompt, cv2.resize(rgb, (320, 240)), ["BACKWARD", "FORWARD", "STOP"], deadline
    )
    dx = float(x - 0.47)
    if abs(dx) > 0.22 or abs(dx) < 0.02 or name == "STOP" or (name == "FORWARD") != (dx > 0):
        raise RuntimeError("docking command does not approach the target")
    # Calibrated stopping distance includes ~7 mm of roll during braking.
    args = dict(
        vx=0.1 if name == "FORWARD" else -0.1,
        vy=0,
        wz=0,
        lift=float(np.clip(-0.44 - z, 0, 0.08)),
        n=round((abs(dx) - 0.007) / 0.004),
    )
    turns[-1].update(points=points, surfaces=xyz, call=dict(tool="drive", args=args))
    feedback = robot.drive(**args)
    turns[-1]["result"] = feedback
    if max(map(abs, feedback["wheels_rad_s"])) > 0.1:
        raise RuntimeError("chassis did not brake")


def control(robot, client, model, rec, turns, instruction, max_turns, deadline, *, mobile=False):
    rgb = robot.image("head")
    points = candidates(rgb)
    if any(not (170 <= x < 490 and 295 <= y < 451) for x, y in points):
        raise ValueError("objects outside head camera crop")
    side = choose(client, model, rec, turns, VISION, rgb[295:451, 170:490], ["left", "right"], deadline)
    xy = points[0 if side == "left" else 1]
    surface = robot.to_world("head", xy).xyz
    turns[-1].update(candidates=points, pixel=xy, surface_m=surface)
    if surface is None:
        raise ValueError("no valid depth")
    hand = side if mobile else "left"
    menu = actions(surface, hand)
    prompt_menu = MENU.replace("left robot", f"{hand} robot")
    history = []
    for _ in range(len(turns), max_turns):
        arm = getattr(robot.state(), hand)
        pose = "start"
        for label, key in zip(
            ("source hover", "source bottom", "destination hover", "destination bottom"),
            ("APPROACH", "DESCEND", "TRANSPORT", "LOWER"),
        ):
            if math.dist(arm.at, menu[key]["args"]["xyz"]) < 0.006:
                pose = label
        grip = "holding cube" if arm["contacts"] == 2 else "open" if arm.gripper > 0.8 else "empty or partial contact"
        prompt = (
            f"{prompt_menu}\nTask: {instruction}\nCompleted: {', '.join(history) or 'none'}"
            f"\nCurrent position: {pose}. Gripper: {grip}. Finger contacts: {arm['contacts']}.\nNext action:"
        )
        image = cv2.resize(robot.image(f"{hand}_wrist"), (224, 168))
        name = choose(client, model, rec, turns, prompt, image, sorted(menu), deadline)
        if history and history[-1] == name:
            raise RuntimeError("repeated command")
        if name in ("LIFT", "TRANSPORT", "LOWER") and arm["contacts"] != 2:
            raise RuntimeError("carrying requires both finger contacts")
        call = menu[name]
        turns[-1].update(call=call, at=arm.at, opening=arm.gripper)
        result = dispatch(robot, json.dumps(call)).result
        turns[-1]["result"] = result
        if not result.get("ok", True):
            raise RuntimeError(f"motion failed: {result}")
        history.append(name)
        if name == "FINISH":
            return
    raise TimeoutError("turn limit reached")


def run_agent(session, out, api_base, model, max_turns, budget_s):
    backend = session.backend
    rec = Records(out, session.info, name="tron2_agent")
    turns = []
    report = dict(policy="vision_action", model=model, success=False, instruction=session.instruction)
    try:
        deadline = time.monotonic() + budget_s
        session.open(Settings(), rec, lambda kind, image, caption: rec.frames(kind, {"all": image}))
        rec.frames("start", session.frames())
        with httpx.Client(base_url=api_base, trust_env=False) as client:
            robot = (MobileRobot if backend.mobile else Robot)(session.dispatch)
            if backend.mobile:
                report["platform"] = "DAM_TRON2A"
                if max_turns < 2:
                    raise TimeoutError("insufficient turns for docking")
                dock(robot, client, model, rec, turns, deadline)
                rec.frames("docked", session.frames())
            control(robot, client, model, rec, turns, session.instruction, max_turns, deadline, mobile=backend.mobile)
        rec.frames("end", session.frames())
        backend.close()
        rec.write_json("final.json", backend._feedback)
        score = evaluate(backend.driver.trace, backend._feedback)
        report.update(evaluation=score, success=score["success"])
        print(score, flush=True)
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        try:
            session.close()
        finally:
            rec.write_json("trace.json", backend.driver.trace)
            rec.write_json("transcript.json", turns)
            rec.write_json("result.json", dict(report, motions=backend.motions))
            rec.close()
    return rec.dir, report["success"]
