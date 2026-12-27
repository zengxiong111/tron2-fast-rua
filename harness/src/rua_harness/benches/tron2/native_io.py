"""JSONL connection to the isolated Isaac RGB-D and motor bridge."""

import base64
import json
import os
import shlex
import subprocess
from pathlib import Path

import cv2
import numpy as np

CAMERAS = ("head", "left_wrist", "right_wrist")


FEEDBACK = frozenset(
    {
        "q",
        "base_pose",
        "mobile_q",
        "mobile",
        "step_id",
        "sim_time_s",
        "openings",
        "jaws_m",
        "net_jaw_contacts_n",
        "requested_openings",
        "motion",
        "frames",
    }
)
MOBILE = frozenset({"base_pose", "chassis_pose", "steering_rad", "wheels_rad_s", "lift_m", "effort"})
MOTION = frozenset({"reached", "status", "joint_error_rad"})


def validate_feedback(row):
    if row.keys() - FEEDBACK or row.get("mobile", {}).keys() - MOBILE or row.get("motion", {}).keys() - MOTION:
        raise RuntimeError("unexpected data in bridge reply")
    for name, frame in row.get("frames", {}).items():
        if name not in CAMERAS or set(frame) != {"K", "T", "w", "h", "rgb", "depth"}:
            raise RuntimeError("unexpected camera metadata")


def decode(data, mode):
    raw = np.frombuffer(base64.b64decode(data, validate=True), np.uint8)
    result = cv2.imdecode(raw, mode)
    if result is None:
        raise ValueError("invalid sensor frame")
    return result


class Bridge:
    def __init__(self, host, folder):
        cmd = "./native_bridge.py"
        if host:
            python = shlex.quote(os.environ.get("TRON2_BRIDGE_PYTHON", "python3"))
            remote = f"cd {shlex.quote(folder)} && {python} -u {cmd}"
            self.process = subprocess.Popen(
                ["ssh", "-T", "-o", "BatchMode=yes", host, remote], stdin=subprocess.PIPE, stdout=subprocess.PIPE
            )
        else:
            import sys

            self.process = subprocess.Popen(
                [sys.executable, "-u", cmd], cwd=folder, stdin=subprocess.PIPE, stdout=subprocess.PIPE
            )

    def call(self, op, **args):
        p = self.process
        p.stdin.write(json.dumps(dict(op=op, **args), allow_nan=False).encode() + b"\n")
        p.stdin.flush()
        line = p.stdout.readline()
        if not line:
            raise RuntimeError("bridge disconnected")
        row = json.loads(line)
        if "error" in row:
            raise RuntimeError(row["error"])
        validate_feedback(row)
        return row

    def capture(self, directory, index, names=CAMERAS):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        row = self.call("capture", names=names)
        if row["frames"].keys() != set(names):
            raise RuntimeError("missing exposure")
        frames = {}
        for key, frame in row.pop("frames").items():
            rgb = cv2.cvtColor(decode(frame["rgb"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            depth = decode(frame["depth"], cv2.IMREAD_UNCHANGED)
            if depth.dtype != np.uint16 or depth.shape != rgb.shape[:2] or depth.shape != (frame["h"], frame["w"]):
                raise ValueError("bad RGB-D dimensions")
            frames[key] = (rgb, depth.astype(float) / 1000, np.array(frame["K"]), np.array(frame["T"]))
            stem = f"{index:03d}-{key}"
            (root / f"{stem}.jpg").write_bytes(base64.b64decode(frame["rgb"]))
            np.savez_compressed(
                root / f"{stem}.npz",
                rgb=rgb,
                depth=frames[key][1],
                K=frames[key][2],
                T=frames[key][3],
                step_id=row["step_id"],
            )
        (root / f"{index:03d}.json").write_text(json.dumps(row, indent=2))
        return row, frames

    def close(self):
        self.process.stdin.close()
        self.process.wait(timeout=10)
