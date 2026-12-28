"""Offline audit of Fast-RUA inputs, independent handle forces and whole-body threshold crossing."""

import argparse
import json
import os
from pathlib import Path

import httpx
import mujoco
import numpy as np
from tron2_sim.deployment import pose_matrix

from .door_policy import (
    GRAMMAR,
    RECOVERY_GRAMMAR,
    TASK,
    parse_plan,
    parse_recovery,
    query,
    recovery_query,
    recovery_task,
)
from .native_door import aperture, chassis, loaded, locate, summary
from .native_grounded import sha
from .native_grounded_audit import exposure
from .native_io import CAMERAS
from .native_motion import NativeMotion, _boxes

# Include trim on both sides of the partition.
NEAR, FAR, HALF_WIDTH, HEIGHT = 0.164, 0.330, 0.5, 2.07
FRAME = (NEAR, FAR, HALF_WIDTH)
# Only the short jamb stops intrude into the otherwise metre-wide opening.
# build_scene.py places them on the side opposite the permitted swing.
STOPS = {"push": (0.213, 0.225, 0.482), "pull": (0.269, 0.281, 0.482)}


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


def door_clearance(motion, row):
    """Lower bound on the door gap after stowing, including both handles and the sliding bolt.

    Project the expanded robot boxes onto each moving part's axes. A positive
    separating distance on any one of the axes proves separation at that frame.
    A nonpositive bound is inconclusive and fails the check conservatively.
    """
    robot = motion._robot
    p, r, e = _boxes(robot.model, robot.data, np.arange(robot.model.ngeom), 0.002)
    base = pose_matrix(row["base_pose"])
    # The Leaf, Bolt and Puck frames share the original grip origin.
    parts = {
        "leaf": [
            ([0.113, 0.335, 0.030], [0.020, 0.49, 1.023]),
            ([0.045, -0.067, 0], [0.045, 0.015, 0.015]),
            ([0.086, -0.067, 0], [0.008, 0.036, 0.036]),
            ([0.162, -0.067, 0], [0.033, 0.031, 0.031]),
        ],
        "puck": [([0, 0, 0], [0.015, 0.073, 0.014])],
        "bolt": [([0.113, -0.16, 0], [0.007, 0.018, 0.010])],
    }
    gaps = []
    for key, boxes in parts.items():
        part = pose_matrix(row[key])
        axes = part[:3, :3].T @ base[:3, :3]
        center = p @ axes.T + part[:3, :3].T @ (base[:3, 3] - part[:3, 3])
        radius = np.einsum("nij,nj->ni", np.abs(axes @ r), e)
        for origin, half in boxes:
            gap = np.abs(center - origin) - radius - half
            gaps.append(np.min(np.max(gap, axis=1)))
    return float(min(gaps))


def sweep_clearance(motion, row, box, section=FRAME):
    """Tighten near-jamb AABBs by clipping the actual triangle mesh to the wall slab.

    A rotated forearm may extend outside the jamb on the near side of the wall.
    An AABB alone combines its lateral extreme with a different point's depth.
    """
    near, far, half_width = section
    lo, hi = box
    robot = motion._robot
    model, data = robot.model, robot.data
    base = pose_matrix(row["base_pose"])
    margin = np.minimum.reduce([half_width + lo[:, 1], half_width - hi[:, 1], HEIGHT - hi[:, 2]])
    active = (lo[:, 0] <= far) & (hi[:, 0] >= near)
    for i in np.flatnonzero(active & (margin < 0.025)):
        mesh = model.geom_dataid[i]
        if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH or mesh < 0:
            continue
        start = model.mesh_vertadr[mesh]
        v = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        pos = v @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i]
        xyz = pos @ base[:3, :3].T + base[:3, 3]
        faces = model.mesh_face[model.mesh_faceadr[mesh] : model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
        span = clip_slab(xyz, faces, near, far)
        if not len(span):
            active[i] = False
        else:
            margin[i] = min(half_width - abs(span[:, 1]).max(), HEIGHT - span[:, 2].max())
    return float(margin[active].min()) if active.any() else None


def clip_slab(vertices, faces, near=NEAR, far=FAR):
    x = vertices[:, 0]
    samples = [vertices[(x >= near) & (x <= far)]]
    for plane in (near, far):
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


def crossing(boxes, direction="push"):
    """Check the jamb and header on every sampled frame with geometry inside the opening."""
    if not boxes:
        return dict(full_crossing=False, trailing_clearance_m=None, min_frame_clearance_m=None)
    start, end = boxes[0], boxes[-1]
    clearance = []
    for near, far, half_width in (FRAME, STOPS[direction]):
        for lo, hi in boxes:
            inside = (lo[:, 0] <= far) & (hi[:, 0] >= near)
            if inside.any():
                clearance.append(
                    min(
                        half_width + lo[inside, 1].min(), half_width - hi[inside, 1].max(), HEIGHT - hi[inside, 2].max()
                    )
                )
    tail = float(end[0][:, 0].min() - FAR)
    margin = float(min(clearance)) if clearance else None
    return dict(
        full_crossing=bool(start[1][:, 0].max() < NEAR and tail > 0 and margin is not None and margin > 0),
        trailing_clearance_m=tail,
        min_frame_clearance_m=margin,
    )


def mechanism(rows):
    """Reconstruct actual joint travel in the rotating door frame, independently of drive targets."""

    def poses(key):
        return np.stack([pose_matrix(r[key]) for r in rows])

    door, handle, bolt = (poses(key) for key in ("leaf", "puck", "bolt"))
    rot = door[:, :3, :3].transpose(0, 2, 1)
    lever = rot @ handle[:, :3, :3]
    angles = np.degrees(np.arctan2(door[:, 1, 0], door[:, 0, 0]))
    press = np.degrees(np.arctan2(lever[:, 1, 2], lever[:, 1, 1]))
    translation = np.einsum("nij,nj->ni", rot, bolt[:, :3, 3] - door[:, :3, 3])
    travel = translation[:, 1]
    for values, key in ((angles, "open_deg"), (press, "lever_deg"), (travel, "bolt_retraction_m")):
        if not np.allclose(values, [r["score"][key] for r in rows], atol=1e-4, rtol=1e-5):
            raise ValueError("inconsistent door telemetry")
    if (
        np.max(abs(translation[:, [0, 2]])) > 0.002
        or abs(angles[0]) > 0.25
        or abs(press[0]) > 2
        or abs(travel[0]) > 0.002
        or np.max(travel) > 0.024
        or np.min(travel) < -0.002
    ):
        raise ValueError("invalid latch geometry or initial state")
    return angles, press, travel


def grip_states(rows):
    """Reconstruct both contact and release from the right fingers, independently of the verdict."""
    forces = np.asarray([r["pad_forces_n"][1] for r in rows], dtype=float)
    requested = np.asarray([r["requested_openings"][1] for r in rows], dtype=float)
    measured = np.asarray([r["openings"][1] for r in rows], dtype=float)
    if forces.shape != (len(rows), 2) or not np.isfinite(forces).all() or np.any(forces < 0):
        raise ValueError("bad handle force")
    for values in (requested, measured):
        if values.shape != (len(rows),) or not np.all((values >= 0) & (values <= 1)):
            raise ValueError("bad gripper opening")
    both = (forces.min(axis=1) >= 0.5) & (requested < 0.1)
    released = (forces.max(axis=1) < 0.01) & (requested > 0.99) & (measured > 0.96)
    if not np.array_equal(released, [r["score"]["released"] for r in rows]):
        raise ValueError("inconsistent release telemetry")
    return both, released


def latch_cycle(rows, angles, press, travel, both):
    """Require physical unlock, loaded swing and unloaded spring return, in order."""
    moving = np.flatnonzero(angles > 0.35)
    if not len(moving):
        return False
    first = moving[0]
    groups = np.split(np.arange(len(rows)), np.flatnonzero(np.diff(both)) + 1)
    for g in groups:
        if not both[g[0]] or (len(g) - 1) * 40 < 500 or first not in g:
            continue
        unlock = g[(g < first) & (press[g] >= 10) & (travel[g] >= 0.0135)]
        opening = g[(g >= first) & (angles[g] - angles[g[0]] >= 5)]
        if not len(unlock) or not len(opening):
            continue
        if np.min(travel[unlock[-1] : first + 1]) < 0.0135:
            continue
        returned = [
            i
            for i in range(g[-1] + 1, len(rows))
            if rows[i]["score"]["released"] and abs(press[i]) < 3 and abs(travel[i]) < 0.003 and angles[i] > 5
        ]
        return bool(returned and abs(press[-1]) < 3 and abs(travel[-1]) < 0.003)
    return False


def score(motion, rows, direction, parked_step):
    if len(rows) < 2 or not (np.diff([r["step_id"] for r in rows]) == 40).all():
        raise ValueError("missing trace samples")
    raw, press, travel = mechanism(rows)
    angles = raw if direction == "push" else -raw
    end = rows[-1]["score"]
    both, released = grip_states(rows)
    grip = latch_cycle(rows, angles, press, travel, both)
    # Evaluate manipulation separately. Passage starts once the released door
    # has cleared the entry threshold and the entire robot is on the near side.
    # The chassis origin can clear the trim before a stowing wrist.
    # Require every link to be on the approach side at the boundary.
    departure = None
    opening = []
    boxes = []
    door_gaps = []
    for i, row in enumerate(rows):
        box = bounds(motion, row)
        if parked_step is not None and row["step_id"] >= parked_step:
            door_gaps.append((door_clearance(motion, row), row["step_id"]))
        if departure is None and released[i] and angles[i] >= 92 and box[1][:, 0].max() < NEAR:
            departure = row["step_id"]
        if departure is None:
            for section in (FRAME, STOPS[direction]):
                margin = sweep_clearance(motion, row, box, section)
                if margin is not None:
                    opening.append(margin)
        else:
            boxes.append(box)
    crossing_stats = crossing(boxes, direction)
    transit = [i for i, r in enumerate(rows) if abs(r["mobile"]["chassis_pose"][0] - 0.247) < 0.36]
    clear = bool(transit and min(angles[transit]) >= 85 and released[transit].all())
    passed = bool(
        grip
        and door_gaps
        and min(door_gaps)[0] > 0
        and end["unlocked_held"]
        and end["opened_after_unlock"]
        and end["spring_returned"]
        and end["unlock_step"] < end["open_step"] < end["return_step"]
        and end["swing"] == direction
        and end["held_push_s"] >= 0.5
        and end["held_push_deg"] >= 5
        and released[-1]
        and clear
        and (not opening or min(opening) > 0)
        and crossing_stats["full_crossing"]
    )
    return dict(
        success=passed,
        post_stow_door_gap_m=min(door_gaps)[0] if door_gaps else None,
        min_gap_step=min(door_gaps)[1] if door_gaps else None,
        transit_min_angle_deg=float(min(angles[transit])) if transit else None,
        swing=direction,
        latch_cycle_verified=grip,
        peak_lever_deg=end["peak_lever_deg"],
        peak_bolt_retraction_m=end["peak_bolt_retraction_m"],
        final_bolt_retraction_m=float(travel[-1]),
        final_lever_deg=float(press[-1]),
        unlock_step=end["unlock_step"],
        open_step=end["open_step"],
        return_step=end["return_step"],
        min_manipulation_margin_m=min(opening) if opening else None,
        held_push_deg=end["held_push_deg"],
        held_push_s=end["held_push_s"],
        final_deg=end["open_deg"],
        peak_deg=end["peak_deg"],
        released=bool(released[-1]),
        chassis_crossed_open_door=clear,
        all_links_withdrawn_step=departure,
        last_trace_step=rows[-1]["step_id"],
        **crossing_stats,
    )


def parking_motion(rows, final):
    """Measure motion near the last camera exposure, including any sub-frame tail."""
    if len(rows) < 6 or any(b["step_id"] - a["step_id"] != 40 for a, b in zip(rows, rows[1:])):
        raise ValueError("missing or irregular trace samples")
    window = rows[-6:]
    if final["step_id"] != window[-1]["step_id"]:
        window = [*window, final]
    xy, yaw = zip(*(chassis(r) for r in window))
    displacement = np.linalg.norm(np.subtract(xy, xy[-1]), axis=1).max()
    heading_range = np.ptp(np.unwrap(yaw))
    return dict(
        final_heading_deg=float(np.degrees(yaw[-1])),
        parking_window_s=(final["step_id"] - window[0]["step_id"]) / 1000,
        parking_offset_m=float(displacement),
        parking_yaw_range_deg=float(np.degrees(heading_range)),
        settled=bool(displacement <= 0.005 and heading_range <= np.deg2rad(1)),
    )


def verify_call(root, index, previous=None):
    prefix = "recovery-" if previous else ""

    def read(name):
        return json.loads((root / (prefix + name + ".json")).read_text())

    protocol, reply = read("protocol"), read("response")
    row, _, images, frames = exposure(root, index)
    payload = recovery_query(protocol["model"], images, previous) if previous else query(protocol["model"], images)
    wire = httpx.Request("POST", "http://offline.invalid/", json=payload).content
    task = recovery_task(previous) if previous else TASK
    if (
        protocol["exposure"] != index
        or protocol["task"] != task
        or protocol["grammar"] != (RECOVERY_GRAMMAR if previous else GRAMMAR)
        or tuple(protocol["cameras"]) != CAMERAS
        or protocol["input_sha256"] != [sha(b) for b in images]
        or protocol["request_sha256"] != sha(wire)
        or reply["model"] != protocol["model"]
        or any(c.isnumeric() for c in task + protocol["grammar"])
    ):
        raise ValueError("model request mismatch")
    choice = reply["choices"][0]
    if choice["finish_reason"] != "stop":
        raise ValueError("incomplete answer")
    return row, frames, protocol, json.loads(choice["message"]["content"])


def verify(root, dam_xml):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    events, end = read("events"), read("end")
    first, frames, protocol, answer = verify_call(root, 0)
    target = locate(frames)
    direction = parse_plan(answer)
    if direction != end["intent"] or target != end["target"]:
        raise ValueError("inconsistent grounding")
    probes = end["probes"]
    retry = None
    if not 1 <= len(probes) <= 2 or probes[0]["direction"] != direction:
        raise ValueError("missing direction test")
    if len(probes) == 2:
        _, _, retry, rec = verify_call(root, probes[0]["index"], direction)
        if retry["model"] != protocol["model"] or rec != end["recovery"] or abs(probes[0]["gain_deg"]) > 0.26:
            raise ValueError("invalid correction")
        direction = parse_recovery(rec, direction)
    if direction != end["direction"] or probes[-1]["direction"] != direction or probes[-1]["gain_deg"] <= 0.26:
        raise ValueError("unconfirmed swing")
    previous = 0
    for test in probes:
        i = test["index"]
        if not previous < i < len(events) or events[i - 1].get("command", {}).get("op") != "move":
            raise ValueError("invalid probe exposure")
        previous = i
        delta = events[i]["estimated_deg"] - events[i - 1]["estimated_deg"]
        if not np.isclose(delta if test["direction"] == "push" else -delta, test["gain_deg"]):
            raise ValueError("invalid visual probe")
    motion = NativeMotion(dam_xml)
    last = -1
    pads, grips = [], []
    for i, event in enumerate(events):
        row, _, _, views = exposure(root, i)
        step = row["step_id"]
        if (
            step != event["step"]
            or step <= last
            or any(not np.allclose(event[k], v, rtol=0, atol=1e-8) for k, v in summary(row).items())
        ):
            raise ValueError("mismatched observations")
        # Check each recorded camera against the measured base and joint FK,
        # including fresh captures after a pause or a direction correction.
        motion.update(row, frames=views)
        pads.append(motion.pad_center("right").copy())
        grips.append(loaded(row))
        if (
            "estimated_deg" in event
            and abs(aperture(views["head"], target, toward=event.get("toward", False)) - event["estimated_deg"]) > 1e-5
        ):
            raise ValueError("inconsistent visual clearance")
        if "command" in event:
            if i + 1 >= len(events) or not step < event["end_step"] <= events[i + 1]["step"]:
                raise ValueError("incomplete command")
        last = step
    for test in probes:
        i = test["index"]
        sign = 1 if test["direction"] == "push" else -1
        if not (grips[i - 1] and grips[i] and sign * (pads[i][0] - pads[i - 1][0]) > 0):
            raise ValueError("direction probe inconsistent with gripper feedback")
    trace = (root / "trace.jsonl").read_bytes()
    rows = [r for line in trace.splitlines() if first["step_id"] <= (r := json.loads(line))["step_id"] <= last]
    if (
        end["step_id"] != last
        or not rows
        or not 0 <= last - rows[-1]["step_id"] < 40
        or rows[0]["step_id"] - first["step_id"] >= 40
    ):
        raise ValueError("missing trace boundary")
    parked_step = next(
        (e["step"] for e in events if e.get("command", {}).get("op") == "drive" and e["opening"] > 0.96), None
    )
    result = score(motion, rows, direction, parked_step)
    result.update(parking_motion(rows, row))
    result["success"] = bool(result["success"] and end["completed"] and result["settled"])
    return dict(
        model=protocol["model"],
        task=TASK,
        plan=answer,
        recovery=end.get("recovery"),
        probes=probes,
        recovery_task=retry["task"] if retry else None,
        recovery_request_sha256=retry["request_sha256"] if retry else None,
        first_exposure=first["step_id"],
        last_exposure=last,
        request_sha256=protocol["request_sha256"],
        trace_sha256=sha(trace),
        **result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--dam-xml", default=os.getenv("DAM_XML"))
    args = parser.parse_args()
    print(json.dumps(verify(args.run, args.dam_xml), indent=2, allow_nan=False))
