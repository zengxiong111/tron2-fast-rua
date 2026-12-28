"""Run next to tron2-mani-sim/examples/isaac_full.py in the generated scene directory."""

import math
import os

import isaac_full as sim


def validate_door(stage):
    from pxr import UsdPhysics

    leaf = "/World/Rack/Leaf"
    hinge = UsdPhysics.RevoluteJoint.Get(stage, "/World/Rack/Hinge")
    mount = UsdPhysics.FixedJoint.Get(stage, "/World/Rack/Mount")

    def endpoints(joint):
        return [str(p) for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()) for p in rel.GetTargets()]

    if not hinge or not mount or endpoints(hinge) != [leaf] or endpoints(mount) != [leaf, sim.PUCK]:
        raise ValueError("expected a world hinge and fixed handle mounting")
    if hinge.GetAxisAttr().Get() != "Z" or hinge.GetPrim().HasAPI(UsdPhysics.DriveAPI, "angular"):
        raise ValueError("expected an unpowered vertical hinge")
    for name, mass in [(leaf, 17.68), (sim.PUCK, 0.32)]:
        link = stage.GetPrimAtPath(name)
        if not link.HasAPI(UsdPhysics.RigidBodyAPI) or UsdPhysics.RigidBodyAPI(link).GetKinematicEnabledAttr().Get():
            raise ValueError("expected dynamic door parts")
        if not math.isclose(UsdPhysics.MassAPI(link).GetMassAttr().Get(), mass, abs_tol=1e-5):
            raise ValueError("unexpected door mass")


class DoorPlant(sim.Plant):
    """Only the isolated evaluator can read the hinge or filtered handle forces."""

    def __init__(self, world, runtime):
        super().__init__(world, runtime)
        self.leaf = self.sim.create_rigid_body_view("/World/Rack/Leaf")
        if self.leaf.count != 1:
            raise ValueError("missing door leaf")
        self.first_angle = None
        self.angle = self.best_pull = self.longest = self.peak = 0.0
        self.release_tick = None
        self.grasp_s = 0.0
        self.pushed = False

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
        *_, z, w = self.leaf.get_transforms()[0]
        self.angle = (180 + math.degrees(2 * math.atan2(z, w))) % 360 - 180
        self.peak = max(self.peak, self.angle)
        if self.command[1] < 0.1 and min(self.normal[2:]) >= 0.5:
            if self.first_angle is None:
                self.first_angle = self.angle
            self.hold_steps[1] += 1
            duration = self.hold_steps[1] * self.dt
            self.longest = max(self.longest, duration)
            gain = self.angle - self.first_angle
            if duration >= 0.5 and gain > self.best_pull:
                self.best_pull = gain
                self.grasp_s = duration
                self.pushed = gain >= 5.0
        else:
            self.hold_steps[1] = 0
            self.first_angle = None

    def snapshot(self):
        row = super().snapshot()
        row["score"] = {
            "open_deg": self.angle,
            "peak_deg": self.peak,
            "longest_s": self.longest,
            "held_push_deg": self.best_pull,
            "held_push_s": self.grasp_s,
            "pushed": self.pushed,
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
