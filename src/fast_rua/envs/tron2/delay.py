"""Inject one wall-clock delay after the first RGB observation, without running a model.

The worker continues stepping. The first and decision observations bracket
the wait at 25 Hz and also include image delivery and action transport.
"""

import argparse
import json
import math
import time
from pathlib import Path

from .__main__ import rollout
from .env import terminal_result

ACTION = {"left": {"close": 1, "lift": 1}}
DELAYS = (0.5, 5.0, 15.0)


def _drift(samples, key, size, *, euclidean):
    values = [frame[key] for frame in samples]
    if any(len(v) != size or not all(map(math.isfinite, v)) for v in values):
        raise ValueError(f"invalid {key} measurement")

    def distance(v):
        if euclidean:
            return math.dist(values[0], v)
        return max(abs(a - b) for a, b in zip(values[0], v, strict=True))

    return dict(start=values[0], end=values[-1], end_drift=distance(values[-1]), peak_drift=max(map(distance, values)))


def summarize(run, report, requested_s, elapsed_s):
    """Compare sampled positions against step 0 through receipt of the action."""
    if requested_s not in DELAYS or not math.isfinite(elapsed_s) or elapsed_s < requested_s:
        raise ValueError("invalid wall-clock wait")
    offset = run["step"]["decision_step"]
    if not report["cameras"] or report["dt_s"] != 0.001 or offset <= 0:
        raise ValueError("expected live camera feedback and positive physics progress")
    step = terminal_result(report, ACTION, run["open"]["state"], offset=offset)
    if dict(step, decision_step=offset) != run["step"] or run["episode"]["actions"] != [ACTION]:
        raise ValueError("record does not match the delayed pickup")
    samples = report["samples"]
    wait = samples[: offset // 40 + 1]
    close = [s["step"] for s in samples if s["action"]["gripper"] == "close"]
    lift = [s["step"] for s in samples if s["action"]["arm"] == "lift"]
    if close != [offset + 160] or lift != [offset + 800]:
        raise ValueError("incorrect delayed action sequence")
    return dict(
        episode_id=step["episode_id"],
        requested_s=requested_s,
        elapsed_s=elapsed_s,
        start_step=wait[0]["step"],
        decision_step=offset,
        wait_sim_s=offset * report["dt_s"],
        sample_hz=25,
        wait_samples=len(wait),
        pad_midpoint_m=_drift(wait, "pad_midpoint", 3, euclidean=True),
        sliders_m=_drift(wait, "sliders_m", 2, euclidean=False),
        left_arm_rad=_drift(wait, "q", 7, euclidean=False),
        target_m=_drift(wait, "scissors_xyz", 3, euclidean=True),
        close_step=close[0],
        lift_step=lift[0],
        final_step=step["physics_steps"],
        motion_status=step["motion_status"],
        lift_m=step["lift_m"],
        other_rise_m=step["other_rise_m"],
        reward=step["rewards"][0],
        pickup_passed=step["pickup_passed"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, required=True, choices=DELAYS)
    parser.add_argument("--out", type=Path, required=True, help="new result directory")
    args = parser.parse_args()
    elapsed_s = None

    def choose(observation, folder):
        nonlocal elapsed_s
        if not observation["images"] or observation["physics_steps"] != 0:
            raise RuntimeError("expected the reset image")
        start = time.monotonic()
        time.sleep(args.seconds)
        elapsed_s = time.monotonic() - start
        return ACTION

    run = rollout(args.out, action=None, choose=choose)
    report = json.loads((args.out / "dojo/result.json").read_text())
    result = summarize(run, report, args.seconds, elapsed_s)
    (args.out / "delay.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False))
    if not result["pickup_passed"]:
        raise SystemExit("delayed pickup failed")


if __name__ == "__main__":
    main()
