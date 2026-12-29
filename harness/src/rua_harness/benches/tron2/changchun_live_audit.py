"""Check the exported PhysX evidence and decode the scanner exposure again."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .changchun_qr import decode


def inspect(rows, scan, station=(0.15, 0.78)):
    if len(rows) < 13 or any(b["step_id"] - a["step_id"] != 40 for a, b in zip(rows, rows[1:])):
        raise ValueError("expected consecutive 25 Hz PhysX records")
    if scan["step_id"] < rows[-1]["step_id"] or scan["step_id"] - rows[-1]["step_id"] >= 40:
        raise ValueError("scanner exposure and trace end disagree")
    held = [r for r in rows if r["contacts"][0] == 2 and min(r["pad_forces_n"][0]) > 0.01]
    outside = [r for r in held if r["puck"][0] < 0.296 and r["puck"][2] > 0.767]
    at_table = [r for r in outside if abs(r["puck"][1] - station[1]) < 0.06 and abs(r["puck"][0] - station[0]) < 0.06]
    carried = False
    continuous = False
    for row in rows:
        if row["contacts"][0] != 2 or min(row["pad_forces_n"][0]) <= 0.01:
            carried = False
        elif row["puck"][0] > 0.37 and row["puck"][2] > 0.767:
            carried = True
        elif carried and row["puck"][0] < 0.296 and row["puck"][2] > 0.767 and abs(row["puck"][1] - station[1]) < 0.06:
            continuous = True
    tail = rows[-10:] + [scan]
    centers = np.asarray([r["puck"][:3] for r in tail])
    distances = np.linalg.norm(centers[:, :2] - station, axis=1) * 1000
    released = all(r["contacts"][0] == 0 and r["openings"][0] > 0.9 for r in tail)
    seated = bool(
        np.all(abs(centers[:, 2] - 0.747) < 0.0015) and np.max(np.linalg.norm(centers - centers[-1], axis=1)) < 0.002
    )
    return dict(
        samples=len(rows),
        step=scan["step_id"],
        sim_s=scan["sim_time_s"],
        outside_samples=len(outside),
        held_at_station_samples=len(at_table),
        peak_rise_mm=max(r["puck"][2] - 0.747 for r in rows) * 1000,
        continuous_grip_samples_ok=continuous,
        released=released,
        seated=seated,
        offset_mm=float(distances[-1]),
        tail_max_mm=float(distances.max()),
        placement_ok=bool(
            outside
            and continuous
            and scan["score"]["settled_s"] >= 0.5
            and at_table
            and released
            and seated
            and distances.max() < 5
            and scan["score"]["success"]
            and "left" in scan["score"]["extracted_by"]
        ),
    )


def audit(folder):
    trace = (folder / "trace.jsonl").read_bytes()
    rows = [json.loads(line) for line in trace.splitlines()]
    scan = json.loads((folder / "scan.json").read_text())
    report = inspect(rows, scan)
    raw = (folder / "scanner.png").read_bytes()
    rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    qr = decode(rgb)
    report.update(
        qr=qr,
        trace_sha256=hashlib.sha256(trace).hexdigest(),
        image_sha256=hashlib.sha256(raw).hexdigest(),
        success=bool(report["placement_ok"] and qr["matched"]),
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    result = audit(parser.parse_args().folder)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(int(not result["success"]))
