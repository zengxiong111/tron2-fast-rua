"""Geometry-assisted TRON2 decisions. The model proposes an action and independent checks may veto it."""

import argparse
import base64
import io
import json
import math
import os
import re
import subprocess
import sys
import time
from hashlib import sha256
from pathlib import Path

from . import infer
from .vision import check_location, receive

SYSTEM = (
    "You control a simulated TRON2 left gripper during a pickup. "
    "Use the camera and measured geometry for this turn only. "
    'Output exactly one JSON object {"action":"..."} with one permitted action and no other keys.'
)


def parse_choice(raw, turn):
    if not isinstance(raw, str) or len(raw) > 1024:
        raise ValueError("invalid reply")
    fence = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", raw.strip(), flags=re.S)
    data = json.loads(fence.group(1) if fence else raw, object_pairs_hook=infer.unique_object)
    if (
        not isinstance(data, dict)
        or set(data) != {"action"}
        or data["action"] not in {1: ("close", "hold"), 2: ("lift", "abort")}[turn]
    ):
        raise ValueError("unexpected model action")
    return data["action"]


def prompt(turn, evidence):
    if turn == 1:
        position = {
            "inside": "INSIDE, the scissors are between the fingers",
            "above": "OUTSIDE, the scissors are below the fingertips and out of reach",
        }[evidence["relation"]]
        return (
            "Pick up the scissors. Only decide whether to close the fingers now. "
            "Choose close if the scissors are between the open fingers, hold if they are outside or uncertain. "
            f"Depth sensor reading: {position}. "
            f"Target coordinates relative to finger center (mm): {mm(evidence['point_local_m'])}. "
            f"Gap half extents (mm): {mm(evidence['gap_half_extents_m'])}. "
            "Permitted actions: close, hold."
        )
    return (
        "Continue picking up the scissors. The previous command was "
        f"{evidence['previous']}. Here is the new camera image. "
        f"Measured finger travel in mm: {mm(evidence['travel_m'])}. "
        f"Remaining gap: {1000 * evidence['opening_m']:.2f} mm. "
        "Each finger travels 40 mm when fully closed and empty. "
        "Choose lift if both fingers moved part way and are stopped around the scissors, "
        "otherwise choose abort. Permitted actions: lift, abort."
    )


def mm(values):
    return [round(1000 * x, 3) for x in values]


def feedback(previous, first, second):
    """A symmetric partial closure is only a proxy for contact, never proof of a grasp."""
    travel = second["sliders_m"]
    if len(travel) != 2 or not all(math.isfinite(x) for x in travel):
        raise ValueError("invalid measured finger travel")
    shift = math.dist(first["pad_midpoint"], second["pad_midpoint"])
    if not math.isfinite(shift):
        raise ValueError("invalid midpoint")
    partial = all(0.005 <= x <= 0.039 for x in travel)
    return dict(
        previous=previous,
        travel_m=travel,
        opening_m=0.08 - sum(travel),
        midpoint_drift_m=shift,
        possible_grasp=previous == "close" and partial and abs(travel[0] - travel[1]) <= 0.003 and shift <= 0.003,
    )


def checked_action(turn, action, evidence):
    if turn == 1 and action in ("close", "hold"):
        if evidence["relation"] == "inside" and evidence["recommended_close"] == 1:
            return action
        return "hold"
    if turn == 2 and action in ("lift", "abort"):
        return action if evidence["possible_grasp"] else "abort"
    raise ValueError("unknown action or turn")


def decide(turn, evidence, png, args, hashes):
    if turn == 1 and evidence["relation"] == "ambiguous":
        return dict(action="hold", reason="ambiguous geometry", geometry=evidence, model=None)
    instruction = prompt(turn, evidence)
    payload = infer.request_payload(png, instruction)
    payload["messages"][0]["content"] = SYSTEM
    reply, timings = infer.infer(args.weights, payload, args.server)
    if reply.get("model") != infer.MODEL or len(reply.get("choices", [])) != 1:
        raise ValueError("unexpected model")
    choice = reply["choices"][0]
    if choice["finish_reason"] != "stop" or choice["message"].get("tool_calls"):
        raise ValueError("incomplete answer")
    raw = choice["message"]["content"]
    proposal = parse_choice(raw, turn)
    action = checked_action(turn, proposal, evidence)
    return dict(
        action=action,
        proposal=proposal,
        vetoed=action != proposal,
        geometry=evidence,
        model=infer.MODEL,
        weights_sha256=hashes,
        system_prompt=SYSTEM,
        instruction=instruction,
        image_sha256=sha256(png).hexdigest(),
        raw_text=raw,
        timings=timings,
    )


def make_geometry():
    from tron2_robodojo.check_rgbd import make_fk
    from tron2_sim.backends import MODEL_XML

    return make_fk(Path(os.environ["TRON2_RUNTIME"]) / MODEL_XML["dach"].relative_to("runtime"))


def verify_frame(packet, files):
    import numpy as np
    from PIL import Image

    sample = packet["sample"]
    with np.load(io.BytesIO(files["npz"]), allow_pickle=False) as frame, Image.open(io.BytesIO(files["png"])) as image:
        if (
            image.size != (960, 640)
            or packet["step"] != sample["step"]
            or frame["step"].item() != sample["step"]
            or frame["episode_id"].item() != packet["episode_id"]
            or not math.isclose(frame["capture_time_s"].item(), 0.001 * sample["step"], abs_tol=1e-8)
            or ("physics_step" in packet and packet["physics_step"] != frame["physics_step"].item())
            or not np.array_equal(frame["q"][:7], sample["q"])
            or not np.array_equal(frame["pad_midpoint_m"], sample["pad_midpoint"])
            or not np.array_equal(frame["rgb"], np.asarray(image))
        ):
            raise ValueError("frame and joint feedback are not from the same observation")


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


def probe(args, fk, hashes):
    """Compare both archived poses, with one fixed task and independent measurements."""
    import numpy as np
    from tron2_robodojo.spatial import classify

    scene = args.archive / "empty-hand"
    report = json.loads((scene / "dojo.json").read_text())
    locations = [
        json.loads((scene / "inference.json").read_text())["location"],
        json.loads((args.archive / "pose-probe/raised-location.json").read_text()),
    ]
    for loc in locations:
        step = loc["step"]
        sample = next(s for s in report["samples"] if s["step"] == step)
        sample = {k: sample[k] for k in ("step", "q", "sliders_m", "pad_midpoint")}
        files = {ext: (scene / f"frame-{step:04d}.{ext}").read_bytes() for ext in ("png", "npz")}
        verify_frame(dict(sample=sample, episode_id=report["episode"]["initial"]["episode_id"], step=step), files)
        if sha256(files["npz"]).hexdigest() != loc["frame_sha256"]:
            raise ValueError("location digest mismatch")
        with np.load(io.BytesIO(files["npz"]), allow_pickle=False) as frame:
            check_location(frame, loc)
        result = decide(1, classify(loc, sample, fk), files["png"], args, hashes)
        result.update(step=step, frame_sha256=loc["frame_sha256"])
        save(args.out / f"frame-{step:04d}.json", result)
        print(step, result["geometry"]["relation"], result.get("proposal"), result["action"], flush=True)


def segment(args):
    # Warm the detector during Kit startup, release its memory before llama-server.
    import numpy as np
    from tron2_robodojo.localize import Sam3, analyze

    detector = Sam3(args.sam3)
    if sys.stdin.readline() != "ready\n":
        raise RuntimeError("reset cancelled")
    frame = args.out / "turn-1.npz"
    with np.load(frame, allow_pickle=False) as data:
        location, _ = analyze(data, detector)
        if location["status"] == "located":
            check_location(data, location)
    location.update(frame_sha256=sha256(frame.read_bytes()).hexdigest())
    save(args.out / "location.json", location)


def observe(packet, turn, first):
    if packet["type"] != "observation" or packet["turn"] != turn or not packet["nonce"]:
        raise ValueError("wrong turn or empty observation identifier")
    if turn == 1:
        if packet["step"] != 0:
            raise ValueError("expected reset")
    elif (
        packet["episode_id"] != first["episode_id"]
        or packet["nonce"] == first["nonce"]
        or packet["physics_step"] != first["physics_step"] + packet["step"]
        or packet["step"] < 640
        or packet["step"] % 400
    ):
        raise ValueError("stale, misaligned or cross-episode observation")
    files = {ext: base64.b64decode(packet[ext], validate=True) for ext in ("png", "npz")}
    if packet["hashes"] != {ext: sha256(data).hexdigest() for ext, data in files.items()}:
        raise ValueError("camera digest mismatch")
    verify_frame(packet, files)
    return files


def interact(args, fk, weights):
    from tron2_robodojo.spatial import classify

    proc_args = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not proc_args:
        raise ValueError("expected a simulator command after --")
    segment_cmd = [
        sys.executable,
        "-m",
        "fast_rua.envs.tron2.guided",
        "_segment",
        "--out",
        str(args.out),
        "--sam3",
        str(args.sam3),
    ]
    with (
        subprocess.Popen(segment_cmd, stdin=subprocess.PIPE) as detector,
        subprocess.Popen(proc_args, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as host,
    ):
        try:
            first = None
            actions = []
            for turn in (1, 2):
                packet = receive(host.stdout, 190, 16 << 20)
                start = time.monotonic()
                files = observe(packet, turn, first)
                print(f"received turn {turn} at simulation step {packet['step']}", flush=True)
                hashes = {k: sha256(data).hexdigest() for k, data in files.items()}
                for ext, data in files.items():
                    (args.out / f"turn-{turn}.{ext}").write_bytes(data)
                if turn == 1:
                    first = packet
                    detector.communicate(b"ready\n", timeout=75)
                    if detector.returncode:
                        raise RuntimeError("SAM3 localization failed")
                    location = json.loads((args.out / "location.json").read_text())
                    if location["frame_sha256"] != hashes["npz"]:
                        raise ValueError("stale localization")
                    evidence = classify(location, packet["sample"], fk)
                else:
                    evidence = feedback(actions[0], first["sample"], packet["sample"])
                decision = decide(turn, evidence, files["png"], args, weights)
                decision.update(
                    elapsed_s=time.monotonic() - start,
                    episode_id=packet["episode_id"],
                    step=packet["step"],
                    turn=turn,
                    hashes=hashes,
                )
                save(args.out / f"decision-{turn}.json", decision)
                actions.append(decision["action"])
                reply = dict(turn=turn, nonce=packet["nonce"], hashes=hashes, action=actions[-1], evidence=decision)
                host.stdin.write((json.dumps(reply, allow_nan=False) + "\n").encode())
                host.stdin.flush()
                print(turn, decision.get("proposal"), actions[-1], decision["elapsed_s"], flush=True)
            result = receive(host.stdout, 340, 2 << 20)
            if result["type"] != "result" or host.wait(timeout=25):
                raise RuntimeError("incomplete episode")
            arm = "lift" if actions[1] == "lift" else "hold"
            if [event["action"] for event in result["turns"]] != actions or result["episode"]["actions"] != [
                {"gripper": actions[0]},
                {"arm": arm},
            ]:
                raise RuntimeError("executed different actions")
            save(args.out / "episode.json", result)
            print(json.dumps(result["episode"]))
        finally:
            for proc in (detector, host):
                if not proc.stdin.closed:
                    proc.stdin.close()
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=25)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("probe", "client", "_segment"):
        p = sub.add_parser(mode)
        p.add_argument("--out", type=Path, required=True)
        if mode != "_segment":
            p.add_argument("--weights", type=Path, required=True)
            p.add_argument("--server", default="llama-server")
        if mode == "probe":
            p.add_argument("--archive", type=Path, default=Path("validation/tron2/vision"))
        else:
            p.add_argument("--sam3", type=Path, required=True)
        if mode == "client":
            p.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.mode == "_segment":
        segment(args)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    weights = {name: infer.digest(args.weights / name) for name in infer.FILES}
    (probe if args.mode == "probe" else interact)(args, make_geometry(), weights)


if __name__ == "__main__":
    main()
