"""Drive one simulated pickup over a private, bidirectional stdio pipe.

The Linux host runs 'vision serve'. The inference machine runs 'vision client'
with the command to launch the host after -- (for example ssh -T ...).
The host sends the current frame only. It accepts one checked action tied to
that frame, never Python code. No HTTP listener or shared filesystem is needed.
"""

import argparse
import base64
import io
import json
import math
import secrets
import select
import subprocess
import sys
import time
from hashlib import sha256
from pathlib import Path

from .env import INSTRUCTION, check_action
from .infer import MODEL, parse_action

EMPTY_HAND = "Raise the empty left hand while leaving the scissors on the table."


def in_pickup_area(point, midpoint):
    """Spatial gate for the fixed scene, independent of timing and instruction checks."""
    return (
        len(point) == 3
        and len(midpoint) == 3
        and math.dist(point[:2], midpoint[:2]) <= 0.025
        and -0.005 <= midpoint[2] - point[2] <= 0.045
    )


def validate(reply, nonce, hashes, midpoint, instruction=INSTRUCTION):
    if not isinstance(reply, dict) or reply.get("nonce") != nonce:
        raise ValueError("stale or missing observation identifier")
    decision, location = reply["decision"], reply["location"]
    if (
        decision["image_sha256"] != hashes["png"]
        or location["frame_sha256"] != hashes["npz"]
        or decision["model"] != MODEL
        or decision["instruction"] != instruction
        or decision["status"] != "accepted"
        or decision["finish_reason"] != "stop"
        or parse_action(decision["raw_text"]) != decision["action"]
    ):
        raise ValueError("unverified image, task or action")
    check_action(decision["action"])
    if (
        location["method"] != "sam3"
        or location["prompt"] != "scissors"
        or location["status"] != "located"
        or location["step"] != 0
        or location["instances"] != 1
        or not 0.35 <= location["score"] <= 1.0
    ):
        raise ValueError("expected one scissors detection on the reset image")
    if not in_pickup_area(location["point_world_m"], midpoint):
        raise ValueError("scissors surface outside the pre-aligned pickup area")
    return decision["action"]


def check_location(frame, location):
    """Confirm a localized surface point against its actual pixel and optical depth."""
    import numpy as np
    from tron2_sim import RGBDFrame

    if location["step"] != frame["step"].item():
        raise ValueError("location and exposure steps differ")
    # RoboDojo indexes pixel edges. RGBDFrame places the first center at (0, 0).
    K = frame["K"].astype(float, copy=True)
    K[:2, 2] -= 0.5
    camera = RGBDFrame(frame["rgb"], frame["depth"], K, frame["world_from_camera"], frame["capture_time_s"].item())
    u, v = location["pixel_xy"]
    if type(u) is not int or type(v) is not int:
        raise ValueError("expected integer column and row")
    measured = camera.to_world((u, v))
    point = np.asarray(location["point_world_m"])
    if (
        point.shape != (3,)
        or not np.allclose(measured, point, rtol=0, atol=1e-6)
        or not np.isclose(camera.depth_m[v, u], location["optical_depth_m"], rtol=0, atol=1e-6)
    ):
        raise ValueError("location disagrees with the RGB-D exposure")
    return camera


def serve(args):
    import numpy as np

    from .__main__ import rollout

    def choose(observation, folder):
        files = {ext: (folder / ("frame-0000." + ext)).read_bytes() for ext in ("png", "npz")}
        hashes = {k: sha256(v).hexdigest() for k, v in files.items()}
        with np.load(folder / "frame-0000.npz", allow_pickle=False) as frame:
            if frame["step"].item() != 0 or not np.array_equal(frame["rgb"], observation["images"][0]):
                raise ValueError("first observation differs from the recorded RGB-D")
            midpoint = frame["pad_midpoint_m"].tolist()
        nonce = secrets.token_hex(16)
        instruction = EMPTY_HAND if args.empty_hand else INSTRUCTION
        start = time.monotonic()
        print(
            json.dumps(
                dict(
                    nonce=nonce, instruction=instruction, **{k: base64.b64encode(v).decode() for k, v in files.items()}
                )
            ),
            flush=True,
        )
        if not select.select([sys.stdin], [], [], 110)[0]:
            raise TimeoutError("vision client did not respond")
        reply = json.loads(sys.stdin.buffer.readline(65536))
        action = validate(reply, nonce, hashes, midpoint, instruction)
        with np.load(io.BytesIO(files["npz"]), allow_pickle=False) as frame:
            check_location(frame, reply["location"])
        reply.pop("nonce")
        reply.update(wait_s=time.monotonic() - start, pad_midpoint_m=midpoint)
        (args.out / "inference.json").write_text(json.dumps(reply, indent=2, allow_nan=False) + "\n")
        return action

    result = rollout(args.out, None, choose=choose)
    print(json.dumps(result, allow_nan=False), flush=True)


def receive(stream, timeout, limit):
    if not select.select([stream], [], [], timeout)[0]:
        raise TimeoutError("simulator response deadline exceeded")
    line = stream.readline(limit)
    if not line.endswith(b"\n"):
        raise RuntimeError("simulator ended unexpectedly or message too large")
    return json.loads(line)


def client(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    launch = args.command
    if launch[:1] == ["--"]:
        launch = launch[1:]
    if not launch:
        raise ValueError("expected a command to run vision serve after --")
    with subprocess.Popen(launch, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            packet = receive(proc.stdout, 190, 16 << 20)
            if packet["instruction"] not in (INSTRUCTION, EMPTY_HAND):
                raise ValueError("unexpected test instruction")
            for ext in ("npz", "png"):
                (out / f"frame-0000.{ext}").write_bytes(base64.b64decode(packet[ext], validate=True))
            print("Received live RGB-D", flush=True)
            subprocess.run(
                [
                    args.sam_python,
                    "-m",
                    "tron2_robodojo.localize",
                    str(out / "frame-0000.npz"),
                    "--sam3",
                    str(args.sam3),
                    "--out",
                    str(out / "sam3"),
                ],
                check=True,
                timeout=75,
            )
            location = json.loads((out / "sam3/result.json").read_text())
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "fast_rua.envs.tron2.infer",
                    "--image",
                    str(out / "frame-0000.png"),
                    "--weights",
                    str(args.weights),
                    "--out",
                    str(out / "decision.json"),
                    "--server",
                    args.server,
                    "--instruction",
                    packet["instruction"],
                ],
                check=True,
                timeout=60,
            )
            reply = dict(
                nonce=packet["nonce"], location=location, decision=json.loads((out / "decision.json").read_text())
            )
            proc.stdin.write((json.dumps(reply, allow_nan=False) + "\n").encode())
            proc.stdin.flush()
            result = receive(proc.stdout, 340, 1 << 20)
            if proc.wait(timeout=20):
                raise RuntimeError("simulator exited unsuccessfully")
            if result["episode"]["actions"] != [reply["decision"]["action"]]:
                raise RuntimeError("executed a different command")
            (out / "episode.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            print(json.dumps(result["step"], allow_nan=False))
        finally:
            proc.stdin.close()
            if proc.poll() is None:
                try:
                    proc.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    proc.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    host = sub.add_parser("serve")
    host.add_argument("--out", required=True, type=Path)
    host.add_argument(
        "--empty-hand",
        action="store_true",
        help="change the model instruction for a control, keep the official pickup reward",
    )
    host.set_defaults(run=serve)
    local = sub.add_parser("client")
    local.add_argument("--out", required=True, type=Path)
    local.add_argument("--sam3", required=True, type=Path)
    local.add_argument("--sam-python", default=sys.executable)
    local.add_argument("--weights", required=True, type=Path)
    local.add_argument("--server", default="llama-server")
    local.add_argument("command", nargs=argparse.REMAINDER)
    local.set_defaults(run=client)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
