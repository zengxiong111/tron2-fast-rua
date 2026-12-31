"""Changchun finished-part trials in Mani-Sim. No connection to a marking head."""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

from tron2_sim.cabinet import AL, BLUE, DARK, Cabinet

from . import cabinet
from .camera_options import camera_selection
from .dynamic import DynamicBackend


@dataclass(frozen=True)
class Station(Cabinet):
    side_table: bool = True
    mass: float = 1.0
    task: str = "scan"
    x: float = 0.15
    y: float = 0.78

    profile: str = "disc"
    lower_pitch: float = 0.200
    upper_pitch: float = 0.300

    @classmethod
    def recorded(cls, scene):
        # Runs saved before the pitch fields used Mani-Sim's original fixed levels.
        return cls(**({"lower_pitch": scene["shelf"] - 0.45, "upper_pitch": 1.15 - scene["shelf"]} | scene))

    def __post_init__(self):
        super().__post_init__()
        if not (0.12 <= self.lower_pitch <= self.shelf - 0.445 and 0.12 <= self.upper_pitch <= 1.285 - self.shelf):
            raise ValueError("shelf spacing outside cabinet")
        if self.task not in ("scan", "pack") or self.profile not in ("disc", "cone", "plate"):
            raise ValueError("unknown station or workpiece")
        if self.profile != "disc" and (self.height != 0.056 or self.diameter != 0.068):
            raise ValueError("use the 56 mm tall photo proxy for cone and plate")

    def part(self):
        if self.profile == "disc":
            return super().part()
        # Estimated dimensions in metres. Lower pilot fits inside the existing nest.
        if self.profile == "plate":
            return [
                (-0.022, 0.02, 0.012),
                (-0.009, 0.045, 0.014),
                (0.003, 0.034, 0.010),
                (0.013, 0.029, 0.010),
                (0.023, 0.025, 0.010),
            ]
        tiers = [(-0.022, 0.025, 0.012), (-0.009, 0.034, 0.014), (0.001, 0.031, 0.006)]
        tiers.extend((0.0055 + i * 0.003, 0.03 - 0.002 * i, 0.003) for i in range(5))
        return tiers + [(0.0235, 0.016, 0.009)]

    def install(self, world, body, main):
        super().install(world, body, main)
        if self.profile == "plate":
            # The square carrier and the top are assumed rigidly joined.
            plate = body.find("geom[@name='boss1']")
            plate.attrib.update(type="box", size=".045 .045 .007")
            geoms = body.findall("geom")
            volumes = []
            for geom in geoms:
                a, b, *c = map(float, geom.get("size").split())
                volumes.append(8 * a * b * c[0] if c else 2 * math.pi * a * a * b)
            for geom, v in zip(geoms, volumes):
                geom.set("mass", str(self.mass * v / sum(volumes)))

    def geometry(self):
        # Shift entire shelf assemblies. The working surface, its rings, the
        # cabinet frame and side station stay in their original coordinates.
        shifts = {
            0: self.shelf - self.lower_pitch - 0.45,
            2: self.shelf + self.upper_pitch - 1.15,
            3: self.shelf + self.upper_pitch - 1.15,
        }
        items = []
        for name, shape, pos, size, color, yaw, solid in super().geometry():
            prefix, _, suffix = name.partition("_")
            level = 1
            if prefix.startswith(("shelf", "lip", "vent", "fastener")):
                level = int(prefix[-1])
            elif prefix.startswith(("stop", "cap")):
                level = (0, 2, 3)[int(suffix)]
            x0, y0, z0 = pos
            items.append((name, shape, (x0, y0, z0 + shifts.get(level, 0)), size, color, yaw, solid))

        def box(name, xyz, size, color):
            items.append((name, "box", xyz, size, color, 0, True))

        x, y, z = self.x, self.y, self.shelf
        if self.task == "scan":
            box("column", (0.405, y + 0.19, z + 0.235), (0.046, 0.052, 0.47), AL)
            box("beam", (0.28, y + 0.19, z + 0.456), (0.25, 0.052, 0.044), AL)
            box("head", (x, y + 0.085, z + 0.441), (0.085, 0.245, 0.078), AL)
            items.append(("lens", "cylinder", (x, y, z + 0.38), (0.036, 0.044), DARK, 0, True))
            for sign in (-1, 1):
                box("jaw" + str(sign), (x + sign * 0.075, y, z + 0.006), (0.014, 0.13, 0.012), BLUE)
        else:
            for sign in (-1, 1):
                box("pad_x" + str(sign), (x + sign * 0.072, y, z + 0.006), (0.012, 0.156, 0.012), (0.68, 0.44, 0.24))
                box("pad_y" + str(sign), (x, y + sign * 0.072, z + 0.006), (0.132, 0.012, 0.012), (0.68, 0.44, 0.24))
        return items


class ProfileBackend(DynamicBackend):
    """Permit finger contact with the machined upper surfaces of the same free body."""

    contact_surfaces = frozenset({"boss3", "boss4", "boss5", "boss6", "boss7", "boss8"})

    def __init__(self, *, dam_xml, cabinet):
        if cabinet.upper_pitch < 0.300:
            # Keep both wrists clear of the front rail before the first wheel command.
            q = list(self.initial_q)
            q[0] = q[7] = 0.52
            self.initial_q = tuple(q)
        super().__init__(dam_xml=dam_xml, cabinet=cabinet)

    def _pad_contact(self, contact):
        if super()._pad_contact(contact):
            return True
        a, b = contact.geom
        if a in self._pads:
            a, b = b, a
        return bool(
            b in self._pads
            and self.model.geom_bodyid[a] == self.model.geom_bodyid[self._block]
            and self.model.geom(a).name in self.contact_surfaces
        )


class ConeBandBackend(ProfileBackend):
    """On the cone alone boss1 is the straight cylindrical grip band, never a plate."""

    contact_surfaces = ProfileBackend.contact_surfaces | {"boss1"}

    def __init__(self, *, dam_xml, cabinet):
        if cabinet.profile != "cone":
            raise ValueError("lower grip band requires cone")
        super().__init__(dam_xml=dam_xml, cabinet=cabinet)


def withdraw(robot, *, correct=False):
    """Task-specific clearance after the policy has requested release and finish."""
    from .angled_cabinet import _drive

    hand = robot.state().left
    if hand["contacts"] or hand["opening"] < 0.9:
        raise ValueError("hand still loaded")
    turn = {}
    raised = _drive(robot, turn, lift=0.0, n=28)
    if abs(raised["lift_m"]) > 0.008:
        raise ValueError("unable to clear packaging")
    from .chassis_feedback import retreat

    retreat(robot, turn, raised, _drive, correct=correct)
    return turn["segments"]


def score(cfg, final, trace):
    """Check physical handoff separately from any downstream equipment event."""
    pos = final["red_block_m"]
    error = math.dist(pos[:2], (cfg.x, cfg.y))

    def grasp(r):
        return min(r["left"]["pad_forces_n"]) > 0.1

    def free(r):
        return not any(r["left"]["pad_forces_n"]) and r["left"]["opening"] > 0.9

    def upright(r):
        w, x, y, z = r["red_block_wxyz"]
        return abs(w * w + x * x + y * y + z * z - 1) < 1e-4 and 1 - 2 * (x * x + y * y) > math.cos(math.radians(5))

    held = 0
    carried = False
    for r in trace:
        x, y, z = r["red_block_m"]
        held = held + 1 if grasp(r) and z > cfg.center[2] + 0.01 else 0
        if held >= 10 and x + cfg.diameter / 2 < cfg.front and abs(y - cfg.y) < 0.05 and abs(x - cfg.x) < 0.05:
            carried = True
    tail = trace[-10:]
    stable = len(tail) == 10 and all(free(r) and upright(r) and math.dist(r["red_block_m"], pos) < 0.002 for r in tail)
    valid = bool(
        trace
        and math.dist(trace[0]["red_block_m"], cfg.center) < 0.003
        and all(
            b["step_id"] - a["step_id"] == 40 and a["episode_id"] == b["episode_id"] for a, b in zip(trace, trace[1:])
        )
        and trace[-1]["episode_id"] == final["episode_id"]
        and abs(final["step_id"] - trace[-1]["step_id"]) <= 80
    )
    passed = bool(
        valid
        and carried
        and stable
        and free(final)
        and upright(final)
        and error < 0.03
        and abs(pos[2] - cfg.center[2]) < 0.002
    )
    if cfg.profile == "plate":
        passed = passed and error + 0.045 * math.sqrt(2) < (0.066 if cfg.task == "pack" else 0.068)
    hand = final["hand_world"]
    clear = all(v[0] < cfg.x - 0.08 for v in (hand["grasp_m"], *hand["tips_m"]))
    return dict(
        success=passed and clear,
        hand_clear=clear,
        placed=passed,
        placement_only=True,
        final_m=pos,
        offset_m=error,
        held_at_station=carried,
        released=free(final),
        stable=stable,
        valid_trace=valid,
        device_confirmed=False,
        pack_complete=False,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--lower-pitch-mm", type=float, default=round(Station.lower_pitch * 1000), help="Bottom to working surface"
    )
    p.add_argument(
        "--upper-pitch-mm", type=float, default=round(Station.upper_pitch * 1000), help="Working surface to shelf above"
    )
    p.add_argument("--task", choices=["scan", "pack"], default="scan")
    p.add_argument("--profile", choices=["disc", "cone", "plate"], default="disc")
    p.add_argument("--lower-band", action="store_true", help="Probe the straight band below the cone")
    p.add_argument("--mass-kg", type=float, default=1.0)
    p.add_argument("--dam-xml", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--api-base", default="http://127.0.0.1:18187/v1")
    p.add_argument("--model", default="Fast-RUA-4B-SFT")
    p.set_defaults(
        angled=True,
        scout=True,
        entry_m=0.135,
        hover_m=0.023,
        approach=(25.0, -55.0, 0.0, -0.005162, 0.007372, 0.002, 0.034),
    )
    args = p.parse_args()
    args.narrow = args.upper_pitch_mm < 300
    if args.narrow:
        args.entry_m, args.hover_m = 0.158, 0.012
        args.approach = (0.0, -35.0, 0.0, -0.00737, 0.00516, -0.001, 0.044)
    if args.lower_band:
        if args.profile != "cone":
            p.error("--lower-band applies only to cone")
        args.hover_m += 0.024
        args.approach = (*args.approach[:5], -0.022, args.approach[6])
    with camera_selection("nominal"):
        return int(
            not cabinet.run(
                args,
                after_release=withdraw,
                backend_factory=ConeBandBackend if args.lower_band else ProfileBackend,
                score=score,
                record_name=args.task,
                fixture=Station(
                    task=args.task,
                    lower_pitch=args.lower_pitch_mm / 1000,
                    upper_pitch=args.upper_pitch_mm / 1000,
                    mass=args.mass_kg,
                    profile=args.profile,
                    height=0.034 if args.profile == "disc" else 0.056,
                ),
            )
        )


if __name__ == "__main__":
    raise SystemExit(main())
