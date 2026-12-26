"""Two live decisions in a single RoboDojo pickup. Run with --out NEW_DIR.

Trusted client over stdio, one JSON line at a time. Echo nonce, turn and hashes,
supply action (close/hold then lift/abort) and optional evidence. The host
checks binding, syntax, timing and execution. Perception and the choice to lift
are the client's responsibility. Abort withholds the lift until task termination.
"""

import argparse
import base64
import json
import math
import os
import secrets
import select
import subprocess
import sys
import time
from hashlib import sha256
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path

from fast_rua.agent_loop.episode import Episode

from .infer import unique_object
from .preflight import check_pickup

ACTIONS = (("close", "hold"), ("lift", "abort"))
DEADLINES = (5200, 6320)  # leave 1680 physics steps to lift
MAX_REPLY = 128 * 1024


def followup_step(grip_step):
    """Wait at least 640 ms of simulated finger motion, then use a fresh capture."""
    return ((grip_step + 640 + 399) // 400) * 400


def command(turn, action):
    if type(turn) is not int or turn not in (1, 2) or action not in ACTIONS[turn - 1]:
        raise ValueError("invalid action for this turn")
    return {"gripper": action} if turn == 1 else {"arm": "lift" if action == "lift" else "hold"}


def check_lift_drift(reference, actual):
    """Compare the measured fingers and active arm at observation and dispatch."""
    for key, count, limit in (("sliders_m", 2, 0.003), ("q", 7, 0.01)):
        start, end = reference[key][:count], actual[key][:count]
        if (
            len(start) != count
            or len(end) != count
            or not all(math.isfinite(x) for x in (*start, *end))
            or any(abs(a - b) > limit for a, b in zip(start, end, strict=True))
        ):
            raise RuntimeError(f"lift rejected after {key} drift or invalid measurement")


class TurnPolicy:
    """Poll only a private pipe in the 25 Hz callback, never the network."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.next_step = 0
        self.observe_at = 0
        self.turn = 1
        self.closed = False
        self.reference = None

    def __call__(self, obs):
        step = obs["step"]
        if step != self.next_step:
            raise RuntimeError("missed control cycle")
        self.next_step += 40
        if self.turn > 2 or step < self.observe_at:
            return {}
        if step == self.observe_at:
            if self.turn == 2:
                self.reference = dict(q=tuple(obs["q"][:7]), sliders_m=tuple(obs["sliders_m"]))
            self.pipe.send(("observation", self.turn, obs))
        if self.pipe.poll(0):
            turn, action = self.pipe.recv()
            if turn != self.turn:
                raise ValueError("stale decision")
            result = command(turn, action)
            if turn == 1:
                self.closed = action == "close"
            elif self.closed and action == "lift":
                check_lift_drift(self.reference, obs)
            self.pipe.send(("accepted", turn, step))
            self.turn += 1
            self.observe_at = followup_step(step)
            return result
        if step >= DEADLINES[self.turn - 1]:
            raise TimeoutError(f"turn {self.turn} exceeded simulation step {step}")
        return {}


def observation(folder, turn, obs):
    import numpy as np
    from PIL import Image

    step = obs["step"]
    files = {ext: folder / f"frame-{step:04d}.{ext}" for ext in ("png", "npz")}
    with np.load(files["npz"], allow_pickle=False) as frame, Image.open(files["png"]) as rgb:
        if (
            int(frame["step"]) != step
            or not np.array_equal(frame["q"][:14], obs["q"])
            or not np.array_equal(frame["rgb"], rgb)
            or not math.isclose(float(frame["capture_time_s"]), step * 0.001, abs_tol=1e-8)
        ):
            raise ValueError("camera and control observations disagree")
        episode_id = int(frame["episode_id"])
        midpoint = frame["pad_midpoint_m"].tolist()
        physics_step = int(frame["physics_step"])
    sample = dict(step=step, q=list(obs["q"][:7]), sliders_m=list(obs["sliders_m"]), pad_midpoint=midpoint)
    data = {ext: path.read_bytes() for ext, path in files.items()}
    return dict(
        type="observation",
        turn=turn,
        step=step,
        sample=sample,
        episode_id=episode_id,
        physics_step=physics_step,
        nonce=secrets.token_hex(16),
        hashes={k: sha256(v).hexdigest() for k, v in data.items()},
        **{k: base64.b64encode(v).decode("ascii") for k, v in data.items()},
    )


def validate_reply(packet, reply):
    if (
        not isinstance(reply, dict)
        or reply.keys() - {"nonce", "turn", "hashes", "action", "evidence"}
        or reply.get("nonce") != packet["nonce"]
        or reply.get("hashes") != packet["hashes"]
        or reply.get("turn") != packet["turn"]
        or not isinstance(reply.get("evidence", {}), dict)
    ):
        raise ValueError("unbound or malformed decision")
    evidence = reply.get("evidence", {})
    context = {key: packet[key] for key in ("turn", "episode_id", "step", "hashes")}
    context["action"] = reply.get("action")
    if any(key in evidence and evidence[key] != value for key, value in context.items()):
        raise ValueError("client evidence does not match observation or action")
    command(reply["turn"], reply.get("action"))
    json.dumps(reply, allow_nan=False)
    return reply["action"]


def finish(report, turns, *, uid=None):
    """Rebuild both Episode chunks from the actual 25 Hz execution trace."""
    ep = report["episode"]
    first, last = ep["initial"], ep["final"]
    n, steps = ep["actions"], ep["physics_steps"]
    samples = report["samples"]
    if (
        report["integration"] != "passed"
        or report["policy"] != "external"
        or report["mode"] != "pickup"
        or report["task"] != "general_pickup"
        or report["robot"] != "DACH_TRON2A"
        or not report["cameras"]
        or report["dt_s"] != 0.001
        or ep["done"] is not True
        or ep["truncated"] is not False
        or n != len(samples)
        or steps != n * 40
        or not 0 < steps <= 8000
        or first["step_id"] != 0
        or last["step_id"] != steps
        or first["episode_id"] != last["episode_id"]
        or last["command_seq"] <= first["command_seq"]
        or len(turns) != 2
    ):
        raise RuntimeError("invalid or incomplete live episode")
    issued = {}
    frames = {frame["step"]: frame for frame in report["frames"]}
    expected = 0
    for i, row in enumerate(turns, 1):
        observed, accepted = row["step"], row["decision_step"]
        if (
            row["turn"] != i
            or row["episode_id"] != first["episode_id"]
            or observed != expected
            or observed not in frames
            or frames[observed]["physics_step"] != row["physics_step"]
            or row["physics_step"] != report["reset_host_step"] + observed
            or type(accepted) is not int
            or accepted % 40
            or not observed <= accepted <= DEADLINES[i - 1]
            or accepted >= steps
        ):
            raise RuntimeError("wrong episode or decision timing")
        frame = samples[observed // 40]
        if row["sample"] != {key: frame[key] for key in ("step", "q", "sliders_m", "pad_midpoint")}:
            raise RuntimeError("recorded observation differs from the trace")
        issued[accepted] = command(i, row["action"])
        expected = followup_step(accepted)

    for index, sample in enumerate(samples):
        step = index * 40
        if sample["step"] != step or sample["action"] != {"gripper": "hold", "arm": "hold", **issued.get(step, {})}:
            raise RuntimeError("unexpected action in pickup trace")
    motion = report["motion_at_end"]
    if turns[1]["action"] == "lift":
        guard = report["lift_preflight"]
        lift_step = turns[1]["decision_step"]
        if turns[0]["action"] == "close":
            check_lift_drift(turns[1]["sample"], samples[lift_step // 40])
        if (
            guard["status"] != "passed"
            or guard["step"] != lift_step
            or guard["sliders_m"] != samples[lift_step // 40]["sliders_m"]
            or not motion
            or motion["episode_id"] != first["episode_id"]
            or motion["operation"] != "servo_j"
            or motion["target_group"] != 0
            or motion["published_frames"] < 2
            or motion["diagnostics"]["unchecked"]
            or (motion["status"] != "reached" and (motion["status"], motion["reason"]) != ("reset", "episode_ended"))
        ):
            raise RuntimeError("missing or inconsistent guarded lift")
    elif motion is not None or "lift_preflight" in report:
        raise RuntimeError("motion after abort")
    reward, lift, other = ep["reward"], ep["lift_m"], report["other_rise_m"]
    if (
        reward not in (0.0, 1.0)
        or ep["success"] is not bool(reward)
        or not math.isfinite(lift)
        or not math.isfinite(other)
        or (reward and lift <= 0.1)
        or report["pickup_passed"] is not (bool(reward) and other <= 0.05)
    ):
        raise RuntimeError("inconsistent official reward")
    episode = Episode(env_args={}, **({"uid": uid} if uid is not None else {}))
    for i, row in enumerate(turns, 1):
        episode.update(dict(actions=[issued[row["decision_step"]]], rewards=[0.0 if i == 1 else reward], done=i == 2))
    return dict(
        type="result",
        episode=episode.record(),
        turns=turns,
        step=dict(
            episode_id=first["episode_id"],
            physics_steps=steps,
            control_cycles=n,
            done=True,
            pickup_passed=report["pickup_passed"],
            reward=reward,
            lift_m=lift,
            other_rise_m=other,
            motion_status=motion["status"] if motion else None,
        ),
    )


def event(pipe, kind, turn, timeout):
    if not pipe.poll(timeout):
        raise TimeoutError(f"no {kind} for turn {turn}")
    try:
        actual, index, data = pipe.recv()
    except EOFError as exc:
        raise RuntimeError("Kit ended unexpectedly, see worker.log") from exc
    if (actual, index) != (kind, turn):
        raise RuntimeError("unexpected Kit event")
    return data


def send(payload):
    print(json.dumps(payload, allow_nan=False), flush=True)


def receive_reply(stream, pipe, timeout=150):
    """Bound both reply length and elapsed time, even if a client stalls mid-line."""
    deadline = time.monotonic() + timeout
    buf = bytearray()
    while len(buf) < MAX_REPLY:
        readable, _, _ = select.select([stream, pipe], [], [], max(0, deadline - time.monotonic()))
        if pipe in readable:
            raise RuntimeError("Kit stopped while waiting, see worker.log")
        if not readable:
            raise TimeoutError("client did not return a decision")
        data = os.read(stream.fileno(), MAX_REPLY - len(buf))
        if not data:
            raise ValueError("truncated or missing decision")
        buf.extend(data)
        if b"\n" in data:
            if buf.count(b"\n") != 1 or not buf.endswith(b"\n"):
                raise ValueError("expected only one response per observation")
            return json.loads(buf, object_pairs_hook=unique_object)
    raise ValueError("oversized decision")


def interact(out, pipe):
    turns = []
    for turn in (1, 2):
        packet = observation(out / "dojo", turn, event(pipe, "observation", turn, 190))
        if turns and (
            packet["episode_id"] != turns[0]["episode_id"] or packet["step"] != followup_step(turns[0]["decision_step"])
        ):
            raise RuntimeError("stale follow-up observation")
        start = time.monotonic()
        send(packet)
        reply = receive_reply(sys.stdin, pipe)
        action = validate_reply(packet, reply)
        pipe.send((turn, action))
        accepted = event(pipe, "accepted", turn, 60)
        row = {k: v for k, v in packet.items() if k not in ("nonce", "png", "npz", "type")}
        row.update(
            action=action, decision_step=accepted, wait_s=time.monotonic() - start, evidence=reply.get("evidence", {})
        )
        turns.append(row)
        (out / "turns.json").write_text(json.dumps(turns, allow_nan=False, indent=2) + "\n")
    return turns


def run(out):
    if out.exists():
        raise FileExistsError(out)
    check_pickup(vision=True)
    out.mkdir(parents=True, exist_ok=False)
    parent, child = Pipe()
    args = [sys.executable, "-u", "-m", "fast_rua.envs.tron2.multiturn", "--out", str(out), "--fd", str(child.fileno())]
    with (
        parent,
        child,
        (out / "worker.log").open("wb") as log,
        subprocess.Popen(
            args, pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
        ) as worker,
    ):
        child.close()
        try:
            turns = interact(out, parent)
            if worker.wait(timeout=300):
                raise RuntimeError("Kit failed, see worker.log")
        finally:
            parent.close()
            if worker.poll() is None:
                try:
                    worker.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    worker.terminate()
                    try:
                        worker.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        worker.kill()
    result = finish(json.loads((out / "dojo/result.json").read_text()), turns)
    (out / "episode.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    send(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.fd is None:
        run(args.out.resolve())
    else:
        from tron2_robodojo.verify_robodojo import run_pickup

        with Connection(args.fd) as pipe:
            run_pickup(TurnPolicy(pipe), out=args.out.resolve() / "dojo", rgbd=True)


if __name__ == "__main__":
    main()
