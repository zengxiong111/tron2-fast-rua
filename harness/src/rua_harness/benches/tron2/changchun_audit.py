"""Replay recorded mobile poses and check fixture contacts and the optical axis."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from tron2_sim.oem_dynamics import build_oem_scene

from .camera_options import camera_selection
from .changchun import Station, score


def scan_alignment(cfg, rows, final, placement_ok):
    """Check the released disc against the optical axis, independently of the policy."""
    centers = np.asarray([r["red_block_m"][:2] for r in [*rows[-10:], final]])
    errors = (centers - [cfg.x, cfg.y]) * 1000
    radii = np.linalg.norm(errors, axis=1)
    return dict(
        xy_error_mm=errors[-1].tolist(),
        radial_mm=float(radii[-1]),
        tail_max_mm=float(max(radii)),
        within_5mm=bool(placement_ok and len(rows) >= 10 and np.all(radii < 5.0)),
    )


def audit(folder, dam_xml):
    def read(stem):
        return json.loads((folder / (stem + ".json")).read_bytes())

    result, rows, final = read("result"), read("trace"), read("final")
    cfg = Station.recorded(result["scene"])
    checks = score(cfg, final, rows)
    with camera_selection("nominal"):
        adapter, _ = build_oem_scene(dam_xml=dam_xml, cabinet=cfg)
    m, d = adapter.model, adapter.data
    part = m.body("red_block").id
    fixture = {m.geom(name).id for name, *_ in cfg.geometry()}
    table = m.geom("side_top").id
    hits = set()
    part_hits = set()
    # The disc normally touches the work surface, seat and destination.
    obstacles = {
        m.geom(name).id
        for name, *_ in cfg.geometry()
        if name.startswith(("sensor", "wire", "bracket", "lip", "shelf", "post", "bolt"))
    }
    support = []
    for row in rows:
        d.qpos[:] = row["qpos"]
        mj.mj_forward(m, d)
        if not np.allclose(d.body(part).xpos, row["red_block_m"], rtol=0, atol=1e-6):
            raise ValueError("inconsistent workpiece trace")
        supported = False
        for contact in d.contact:
            a, b = map(int, contact.geom)
            if b in fixture:
                a, b = b, a
            if a not in fixture:
                continue
            if m.geom_bodyid[b] == part:
                supported |= a == table
                if a in obstacles and contact.dist < 0:
                    part_hits.add(m.geom(a).name)
            elif m.geom_bodyid[b] != 0 and contact.dist < 0:
                hits.add((m.geom(a).name, m.body(m.geom_bodyid[b]).name))
        support.append(supported)
    visible = None
    if cfg.task == "scan":
        # Start immediately below the lower lens face. This checks a ray, not a code.
        hit = np.array([-1], dtype=np.int32)
        mj.mj_ray(m, d, np.array([cfg.x, cfg.y, cfg.shelf + 0.357]), np.array([0.0, 0.0, -1.0]), None, 1, -1, hit)
        visible = bool(hit[0] >= 0 and m.geom_bodyid[hit[0]] == part)
    ok = bool(
        result["success"]
        and checks["success"]
        and not hits
        and not part_hits
        and all(support[-10:])
        and visible is not False
    )
    return dict(
        task=cfg.task,
        profile=cfg.profile,
        mass_kg=cfg.mass,
        model=result["model"],
        placement_audited=ok,
        scan_alignment=scan_alignment(cfg, rows, final, ok) if cfg.task == "scan" else None,
        axis_hits_part=visible,
        sampled_robot_contacts=sorted(hits),
        sampled_part_obstacles=sorted(part_hits),
        supported=all(support[-10:]),
        samples=len(rows),
        checks=checks,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--dam-xml", type=Path, required=True)
    p.add_argument("--require-5mm", action="store_true", help="Require a stable, audited scan placement under 5 mm")
    args = p.parse_args()
    report = audit(args.folder, args.dam_xml)
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.require_5mm and not (report["scan_alignment"] or {}).get("within_5mm"):
        raise SystemExit(1)
    raise SystemExit(int(not report["placement_audited"]))
