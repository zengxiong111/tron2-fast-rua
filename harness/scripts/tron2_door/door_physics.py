"""Run next to tron2-mani-sim/examples/isaac_full.py in the generated scene directory."""

import math
import os

import isaac_full as sim
import numpy as np

LEAF = "/World/Rack/Leaf"
BOLT = "/World/Rack/Bolt"
SLIDER = "/World/Rack/BoltJoint"
STROKE_M = 0.022
STRIKE_M = 0.0135  # 13 mm of engagement plus the tip sweep at the edge of the strike.
FULL_PRESS_DEG = 21.0


def validate_door(stage):
    from pxr import UsdPhysics

    hinge = UsdPhysics.RevoluteJoint.Get(stage, "/World/Rack/Hinge")
    lever = UsdPhysics.RevoluteJoint.Get(stage, "/World/Rack/LeverJoint")
    slider = UsdPhysics.PrismaticJoint.Get(stage, SLIDER)
    for joint, axis, bodies in (
        (hinge, "Z", ([], [LEAF])),
        (lever, "X", ([LEAF], [sim.PUCK])),
        (slider, "Y", ([LEAF], [BOLT])),
    ):
        if not joint or joint.GetAxisAttr().Get() != axis:
            raise ValueError(f"missing joint along {axis}")
        ends = tuple([str(p) for p in rel.GetTargets()] for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()))
        if ends != bodies or not joint.GetJointEnabledAttr().Get():
            raise ValueError(f"incorrect joint {joint.GetPath()}")
    if hinge.GetPrim().HasAPI(UsdPhysics.DriveAPI, "angular"):
        raise ValueError("expected an unpowered hinge")
    for joint, axis in ((lever, "angular"), (slider, "linear")):
        drive = UsdPhysics.DriveAPI.Get(joint.GetPrim(), axis)
        if not drive or drive.GetStiffnessAttr().Get() <= 0 or drive.GetDampingAttr().Get() <= 0:
            raise ValueError(f"expected a damped return spring on {joint.GetPath()}")
    if not math.isclose(slider.GetUpperLimitAttr().Get(), STROKE_M, abs_tol=1e-6):
        raise ValueError("wrong bolt travel")
    for name, mass in [(LEAF, 17.60), (sim.PUCK, 0.32), (BOLT, 0.08)]:
        link = stage.GetPrimAtPath(name)
        if not link.HasAPI(UsdPhysics.RigidBodyAPI) or UsdPhysics.RigidBodyAPI(link).GetKinematicEnabledAttr().Get():
            raise ValueError("expected dynamic door parts")
        if not math.isclose(UsdPhysics.MassAPI(link).GetMassAttr().Get(), mass, abs_tol=1e-5):
            raise ValueError("unexpected door mass")


def measure(leaf, handle, bolt):
    """Leaf yaw, lever depression and bolt travel from physical poses (xyz, wxyz)."""
    _, _, _, w, x, y, z = leaf
    yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    # Project conjugate(leaf) * handle onto the spindle axis. The quaternion
    # double cover makes wrapping necessary even for this short lever travel.
    a, b, c, d = handle[3:]
    rel_w = w * a + x * b + y * c + z * d
    rel_x = w * b - x * a - y * d + z * c
    press = (180 - math.degrees(2 * math.atan2(rel_x, rel_w))) % 360 - 180
    # All three body frames coincide at rest. A global y difference is
    # incorrect once the leaf swings, so project onto the moving local y.
    axis = (2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x))
    stroke = sum((bolt[i] - leaf[i]) * v for i, v in enumerate(axis))
    if not all(math.isfinite(v) for v in (yaw, press, stroke)):
        raise RuntimeError("non-finite door state")
    return yaw, press, stroke


def cam_target(press):
    """A linear cam moves the bolt's spring seat. Contact can still block travel."""
    return STROKE_M * min(1.0, max(0.0, press / FULL_PRESS_DEG))


def continuous_steering(raw, previous):
    """Keep the nearest equivalent steering angles across PhysX revolute wraps."""
    if previous is None:
        return raw.copy()
    return raw + math.tau * np.rint((previous - raw) / math.tau)


class DoorPlant(sim.Plant):
    """The motor interface provides no command for the bolt, lever or hinge."""

    def __init__(self, world, runtime):
        from pxr import UsdPhysics

        super().__init__(world, runtime)
        self.leaf = self.sim.create_rigid_body_view(LEAF)
        self.bolt = self.sim.create_rigid_body_view(BOLT)
        if self.leaf.count != 1 or self.bolt.count != 1:
            raise ValueError("missing door leaf or bolt")
        spring = UsdPhysics.DriveAPI.Get(world.stage.GetPrimAtPath(SLIDER), "linear")
        self.spring_seat = spring.GetTargetPositionAttr()
        self.target = float(self.spring_seat.Get())
        self.first_angle = None
        self.best_pull = self.longest = self.peak = self.grasp_s = 0.0
        self.peak_press = self.peak_stroke = 0.0
        self.release_tick = self.unlock_tick = self.open_tick = self.return_tick = None
        self.armed = False
        self._measure()

    def read(self):
        super().read()
        # Convert only the four continuous steering encoders, after the physics
        # read. Mani-Sim holds a steering reference while braking. Comparing
        # that reference with wrapped angles would command a spurious full turn.
        ids = self.mi[1:5]
        self.steering = continuous_steering(self.q[ids], getattr(self, "steering", None))
        self.q[ids] = self.steering

    def _measure(self):
        self.leaf_pose = sim.pose(self.leaf.get_transforms()[0])
        self.bolt_pose = sim.pose(self.bolt.get_transforms()[0])
        self.angle, self.press, self.stroke = measure(self.leaf_pose, self.part, self.bolt_pose)

    def execute(self, op, **args):
        # Schedule the requested gripper release on the physics clock while the
        # wheels keep rolling. This only changes the existing gripper servo target.
        release = args.pop("release_ms", None)
        if release is None:
            return super().execute(op, **args)
        if op != "drive" or type(release) is not int or not 0 < release < 40 * args["n"]:
            raise ValueError("release must be inside a drive segment")
        self.release_tick = self.tick + release
        try:
            return super().execute(op, **args)
        finally:
            self.release_tick = None

    def step(self):
        if self.tick == self.release_tick:
            self.command[1] = 1.0
        super().step()

    def _score_step(self):
        # Mani-Sim calls this once per PhysX step after reading all actual poses.
        # The measured spindle angle alone moves the spring seat for the next
        # step. Neither a desired hand pose nor the evaluator can open the door.
        self._measure()
        target = cam_target(self.press)
        if abs(target - self.target) > 1e-6:
            if not self.spring_seat.Set(target):
                raise RuntimeError("could not update bolt spring")
            self.target = target

        opening = abs(self.angle)
        self.peak = max(self.peak, opening)
        self.peak_press = max(self.peak_press, self.press)
        self.peak_stroke = max(self.peak_stroke, self.stroke)
        if self.command[1] < 0.1 and min(self.normal[2:]) >= 0.5:
            if self.first_angle is None:
                self.first_angle = opening
            self.hold_steps[1] += 1
            duration = self.hold_steps[1] * self.dt
            self.longest = max(self.longest, duration)
            if opening < 1.0:
                self.armed = self.stroke >= STRIKE_M and self.press >= 10.0
                if self.armed and self.unlock_tick is None:
                    self.unlock_tick = self.tick
            gain = opening - self.first_angle
            if duration >= 0.5 and gain > self.best_pull:
                self.best_pull = gain
                self.grasp_s = duration
            if self.armed and gain >= 5.0 and duration >= 0.5 and self.open_tick is None:
                self.open_tick = self.tick
        else:
            self.hold_steps[1] = 0
            self.first_angle = None
            self.armed = False
        if self.open_tick is not None and self.return_tick is None and self.command[1] > 0.99:
            if self.stroke <= 0.003 and abs(self.press) < 3.0 and max(self.normal[2:]) < 0.01:
                self.return_tick = self.tick

    def snapshot(self):
        row = super().snapshot()
        row.update(leaf=self.leaf_pose, bolt=self.bolt_pose)
        row["score"] = {
            "open_deg": self.angle,
            "peak_deg": self.peak,
            "swing": "push" if self.angle > 1 else "pull" if self.angle < -1 else "closed",
            "lever_deg": self.press,
            "peak_lever_deg": self.peak_press,
            "bolt_retraction_m": self.stroke,
            "peak_bolt_retraction_m": self.peak_stroke,
            "bolt_target_m": self.target,
            "unlocked": self.stroke >= STRIKE_M,
            "unlocked_held": self.unlock_tick is not None,
            "opened_after_unlock": self.open_tick is not None,
            "spring_returned": self.return_tick is not None,
            "unlock_step": self.unlock_tick,
            "open_step": self.open_tick,
            "return_step": self.return_tick,
            "longest_s": self.longest,
            "held_push_deg": self.best_pull,
            "held_push_s": self.grasp_s,
            "pushed": self.best_pull >= 5.0,
            "released": float(self.command[1]) > 0.99
            and row["openings"][1] > 0.96
            and float(max(self.normal[2:])) < 0.01,
            "base_over_threshold_m": self.base[0] - 0.315,
        }
        return row


if __name__ == "__main__":
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "active_gpu": int(os.getenv("TRON2_ISAAC_GPU", "0")),
            "physics_gpu": 0,
            "multi_gpu": False,
            "disable_viewport_updates": True,
            "limit_cpu_threads": 4,
        }
    )
    try:
        sim.validate_puck = validate_door
        sim.Plant = DoorPlant
        sim.run()
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()
