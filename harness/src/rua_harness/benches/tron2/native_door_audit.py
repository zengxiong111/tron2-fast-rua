"""Offline audit of Fast-RUA inputs, independent handle forces and whole-body threshold crossing."""

import argparse
import json
import os
from pathlib import Path

import httpx
import mujoco
import numpy as np
from tron2_sim.deployment import pose_matrix

from .native_door import GRAMMAR, TASK, aperture, locate, parse_plan, query
from .native_grounded import sha
from .native_grounded_audit import exposure
from .native_io import CAMERAS
from .native_motion import NativeMotion, _boxes

# Include trim on both sides of the partition.
NEAR, FAR, HALF_WIDTH, HEIGHT = 0.164, 0.330, 0.5, 2.07


def bounds(motion, row):
    """Conservative axis-aligned world bounds of all robot visual and collision meshes."""
    motion.update(row)
    robot = motion._robot
    ids = np.arange(robot.model.ngeom)
    p, r, e = _boxes(robot.model, robot.data, ids, 0.002)
    base = pose_matrix(row["base_pose"])
    axes = base[:3, :3]
    center = p @ axes.T + base[:3, 3]
    radius = np.einsum("nij,nj->ni", np.abs(axes @ r), e)
    return center - radius, center + radius


def sweep_clearance(motion, row, box):
    """Tighten near-jamb AABBs by clipping the actual triangle mesh to the wall slab.

    A rotated forearm may extend outside the jamb on the near side of the wall.
    An AABB alone combines its lateral extreme with a different point's depth.
    """
    lo, hi = box
    robot = motion._robot
    model, data = robot.model, robot.data
    base = pose_matrix(row["base_pose"])
    margin = np.minimum.reduce([HALF_WIDTH + lo[:, 1], HALF_WIDTH - hi[:, 1], HEIGHT - hi[:, 2]])
    active = (lo[:, 0] <= FAR) & (hi[:, 0] >= NEAR)
    for i in np.flatnonzero(active & (margin < 0.025)):
        mesh = model.geom_dataid[i]
        if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH or mesh < 0:
            continue
        start = model.mesh_vertadr[mesh]
        v = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        pos = v @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i]
        xyz = pos @ base[:3, :3].T + base[:3, 3]
        faces = model.mesh_face[model.mesh_faceadr[mesh] : model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
        span = clip_slab(xyz, faces)
        if not len(span):
            active[i] = False
        else:
            margin[i] = min(HALF_WIDTH - abs(span[:, 1]).max(), HEIGHT - span[:, 2].max())
    return float(margin[active].min()) if active.any() else None


def clip_slab(vertices, faces):
    x = vertices[:, 0]
    samples = [vertices[(x >= NEAR) & (x <= FAR)]]
    for plane in (NEAR, FAR):
        if x.min() >= plane or x.max() <= plane:
            continue
        sides = x[faces] < plane
        crossing = faces[sides.any(axis=1) & ~sides.all(axis=1)]
        a, b = crossing.ravel(), np.roll(crossing, 1, axis=1).ravel()
        keep = (x[a] < plane) != (x[b] < plane)
        p, q = vertices[a[keep]], vertices[b[keep]]
        t = (plane - p[:, 0]) / (q[:, 0] - p[:, 0])
        samples.append(p + (q - p) * t[:, None])
    return np.concatenate(samples, axis=0)


def crossing(boxes):
    """Check the jamb and header on every sampled frame with geometry inside the opening."""
    start, end = boxes[0], boxes[-1]
    clearance = []
    for lo, hi in boxes:
        inside = (lo[:, 0] <= FAR) & (hi[:, 0] >= NEAR)
        if inside.any():
            clearance.append(
                min(HALF_WIDTH + lo[inside, 1].min(), HALF_WIDTH - hi[inside, 1].max(), HEIGHT - hi[inside, 2].max())
            )
    tail = float(end[0][:, 0].min() - FAR)
    margin = float(min(clearance)) if clearance else None
    return dict(
        full_crossing=bool(start[1][:, 0].max() < NEAR and tail > 0 and margin is not None and margin > 0),
        trailing_clearance_m=tail,
        min_frame_clearance_m=margin,
    )


def score(motion, rows):
    if len(rows) < 2 or not (np.diff([r["step_id"] for r in rows]) == 40).all():
        raise ValueError("missing trace samples")
    handles = np.array([r["puck"] for r in rows])
    yaw = np.degrees(2 * np.arctan2(handles[:, 6], handles[:, 3]))
    angles = np.array([r["score"]["open_deg"] for r in rows])
    if (
        not np.isfinite(angles).all()
        or abs(angles[0]) > 0.25
        or not np.allclose((yaw - angles + 180) % 360 - 180, 0, atol=0.25)
    ):
        raise ValueError("inconsistent door and handle rotation")
    end = rows[-1]["score"]
    forces = np.array([r["pad_forces_n"][1] for r in rows])
    if not np.isfinite(forces).all():
        raise ValueError("bad handle force")
    both = (forces.min(axis=1) >= 0.5) & np.array([r["requested_openings"][1] < 0.1 for r in rows])
    groups = np.split(np.arange(len(rows)), np.flatnonzero(np.diff(both)) + 1)
    grip = any(both[g[0]] and len(g) >= 12 and angles[g[-1]] - angles[g[0]] >= 4 for g in groups)
    # Evaluate manipulation separately. Passage starts once the released door
    # has cleared the entry threshold and the entire robot is on the near side.
    departure = next(
        (i for i, r in enumerate(rows) if r["score"]["released"] and angles[i] >= 92 and r["base_pose"][0] < -0.35),
        len(rows) - 1,
    )
    opening = []
    boxes = []
    for i, row in enumerate(rows):
        box = bounds(motion, row)
        if i < departure:
            margin = sweep_clearance(motion, row, box)
            if margin is not None:
                opening.append(margin)
        else:
            boxes.append(box)
    crossing_stats = crossing(boxes)
    transit = [i for i, r in enumerate(rows) if abs(r["mobile"]["chassis_pose"][0] - 0.247) < 0.36]
    clear = bool(transit and min(angles[transit]) >= 85 and all(rows[i]["score"]["released"] for i in transit))
    passed = bool(
        grip
        and end["held_push_s"] >= 0.5
        and end["held_push_deg"] >= 5
        and end["released"]
        and clear
        and (not opening or min(opening) > 0)
        and crossing_stats["full_crossing"]
    )
    return dict(
        success=passed,
        min_manipulation_margin_m=min(opening) if opening else None,
        held_push_deg=end["held_push_deg"],
        held_push_s=end["held_push_s"],
        final_deg=end["open_deg"],
        peak_deg=end["peak_deg"],
        released=end["released"],
        chassis_crossed_open_door=clear,
        last_trace_step=rows[-1]["step_id"],
        **crossing_stats,
    )


def verify(root, dam_xml):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    events, end = read("events"), read("end")
    protocol, reply = read("protocol"), read("response")
    first, _, images, frames = exposure(root, 0)
    payload = query(protocol["model"], images)
    wire = httpx.Request("POST", "http://offline.invalid/", json=payload).content
    if (
        protocol["task"] != TASK
        or protocol["grammar"] != GRAMMAR
        or tuple(protocol["cameras"]) != CAMERAS
        or protocol["input_sha256"] != [sha(b) for b in images]
        or protocol["request_sha256"] != sha(wire)
        or reply["model"] != protocol["model"]
    ):
        raise ValueError("model request mismatch")
    choice = reply["choices"][0]
    answer = json.loads(choice["message"]["content"])
    target = locate(frames)
    if choice["finish_reason"] != "stop" or parse_plan(answer) != end["intent"] or target != end["target"]:
        raise ValueError("inconsistent grounding")
    last = -1
    for i, event in enumerate(events):
        row, _, _, views = exposure(root, i)
        step = row["step_id"]
        if step != event["step"] or step <= last:
            raise ValueError("mismatched observations")
        if "estimated_deg" in event and abs(aperture(views["head"], target) - event["estimated_deg"]) > 1e-5:
            raise ValueError("inconsistent visual clearance")
        if "command" in event:
            if i + 1 >= len(events) or not step < event["end_step"] <= events[i + 1]["step"]:
                raise ValueError("incomplete command")
        last = step
    trace = (root / "trace.jsonl").read_bytes()
    rows = [r for line in trace.splitlines() if first["step_id"] <= (r := json.loads(line))["step_id"] <= last]
    if (
        end["step_id"] != last
        or not rows
        or not 0 <= last - rows[-1]["step_id"] < 40
        or rows[0]["step_id"] - first["step_id"] >= 40
    ):
        raise ValueError("missing trace boundary")
    result = score(NativeMotion(dam_xml), rows)
    result["success"] = bool(result["success"] and end["completed"])
    return dict(
        model=protocol["model"],
        task=TASK,
        plan=answer,
        recovery=end.get("recovery"),
        probe_deg=end.get("probe_deg"),
        first_exposure=first["step_id"],
        last_exposure=last,
        request_sha256=sha(wire),
        trace_sha256=sha(trace),
        **result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--dam-xml", default=os.getenv("DAM_XML"))
    args = parser.parse_args()
    print(json.dumps(verify(args.run, args.dam_xml), indent=2, allow_nan=False))
