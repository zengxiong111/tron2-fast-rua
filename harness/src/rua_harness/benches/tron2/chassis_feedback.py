"""Measured DAM retreat in the original chassis frame. Simulation only."""

import argparse
import json
import math
from pathlib import Path


def planar(mobile):
    x, y, z, w, i, j, k = mobile["chassis_pose"]
    if not all(math.isfinite(v) for v in (x, y, z, w, i, j, k)) or abs(w * w + i * i + j * j + k * k - 1) > 0.001:
        raise ValueError("invalid DAM chassis pose")
    return x, y, math.atan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k))


def displacement(start, end):
    x, y, heading = planar(start)
    x1, y1, heading1 = planar(end)
    dx, dy = x1 - x, y1 - y
    c, s = math.cos(heading), math.sin(heading)
    return dict(
        reverse_m=-(dx * c + dy * s), left_m=dy * c - dx * s, yaw_rad=math.remainder(heading1 - heading, 2 * math.pi)
    )


def steering(end):
    errors = [abs(math.remainder(a, math.pi)) for a in end["steering_rad"]]
    efforts = end["effort"][1:5]
    speeds = end["wheels_rad_s"]
    if any(len(v) != 4 for v in (errors, efforts, speeds)) or not all(
        math.isfinite(v) for v in [*errors, *efforts, *speeds]
    ):
        raise ValueError("invalid wheel feedback")
    return dict(
        steering_error_deg=[math.degrees(a) for a in errors],
        steering_saturated=[abs(v) >= 9.99 for v in efforts],
        stopped=max(map(abs, speeds)) <= 0.1,
    )


def retreat(robot, turn, start, drive, *, correct=False):
    """Preserve the original first command. Limit cumulative additional travel and retries."""
    previous = 0.0
    for attempt in range(3):
        remaining = 0.09 * 0.04 * 48 - previous
        ticks = 48 if not attempt else min(24, max(1, round(remaining / (0.09 * 0.04))))
        end = drive(robot, turn, lift=0.0, vx=-0.09, n=ticks)
        feedback = displacement(start, end)
        turn["segments"][-1]["retreat"] = feedback
        reverse = feedback["reverse_m"]
        if not correct:
            return
        status = steering(end)
        if not status["stopped"] or any(status["steering_saturated"]) or max(status["steering_error_deg"]) > 10:
            # Do not keep driving against a stalled module.
            return
        if (
            abs(feedback["left_m"]) > 0.03
            or abs(feedback["yaw_rad"]) > 0.1
            or reverse > 0.20
            or abs(end["lift_m"]) > 0.008
        ):
            raise ValueError("departure outside simulation corridor")
        if reverse >= 0.15:
            return
        if reverse - previous < 0.002:
            raise ValueError("chassis stalled during departure")
        previous = reverse
        hand = robot.state().left
        if hand["contacts"] or hand["opening"] < 0.9:
            raise ValueError("unexpected contact during departure")


def audit(result):
    segments = result["exit_moves"]
    start = segments[0]["result"]
    moves = segments[1:]
    if not moves or any(m["call"]["tool"] != "drive" or m["call"]["args"]["vx"] >= 0 for m in moves):
        raise ValueError("expected reverse drive after lift")
    nominal = sum(-m["call"]["args"]["vx"] * m["call"]["args"]["n"] * 0.04 for m in moves)
    end = moves[-1]["result"]
    d = displacement(start, end)
    status = steering(end)
    passed = (
        0.15 <= d["reverse_m"] <= 0.20
        and abs(d["left_m"]) <= 0.03
        and abs(d["yaw_rad"]) <= 0.1
        and status["stopped"]
        and not any(status["steering_saturated"])
        and max(status["steering_error_deg"]) <= 10
    )
    return dict(
        **d,
        **status,
        retreat_ok=passed,
        commanded_m=nominal,
        fraction=d["reverse_m"] / nominal,
        final_steering_effort_nm=end["effort"][1:5],
        final_max_wheel_rad_s=max(map(abs, end["wheels_rad_s"])),
        reverse_at_least_150mm=d["reverse_m"] >= 0.15,
    )


def saturation(rows, commands):
    """Count sampled steering saturation for the final straight reverse command."""
    command = [c for c in commands if c["op"] == "drive" and c["vx"] < 0 and c["vy"] == c["wz"] == 0][-1]
    start = command["step_id"]
    stop = start + 40 * command["n"]
    report = {}
    for key, a, b in [("drive", start, stop), ("brake", stop, stop + 800)]:
        samples = [r for r in rows if a < r["step_id"] <= b]
        if [r["step_id"] for r in samples] != list(range((a // 40 + 1) * 40, b + 1, 40)):
            raise ValueError("incomplete 25 Hz trace")
        report[key] = dict(
            samples=len(samples),
            saturated_samples=[sum(abs(r["mobile"]["effort"][i]) >= 9.99 for r in samples) for i in range(1, 5)],
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result", type=Path)
    p.add_argument("--recording", type=Path, help="folder containing the matching PhysX trace and command log")
    args = p.parse_args()
    report = audit(json.loads(args.result.read_text()))
    if args.recording:
        report["steering"] = saturation(
            *(
                [json.loads(line) for line in (args.recording / name).read_text().splitlines()]
                for name in ("trace.jsonl", "commands.jsonl")
            )
        )
    print(json.dumps(report, indent=2, allow_nan=False))
