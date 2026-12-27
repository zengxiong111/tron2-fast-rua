"""Run the cabinet policy locally with a live Isaac Sim PhysX driver.

MuJoCo supplies camera images, FK and collision previews from returned poses.
The remote PhysX simulation owns the evolving task state and the verdict.
"""

import numpy as np
from tron2_sim.cabinet import Cabinet
from tron2_sim.oem_dynamics import build_oem_scene
from tron2_sim.oem_gripper import set_oem_pose

from . import cabinet
from .backend import _Unreachable
from .dynamic import DynamicBackend


class _PhysXDriver:
    def __init__(self, dam_xml, cabinet):
        from .isaac_rpc import request

        self._request = request
        self.trace = []
        self._pending = request("state")
        if self._pending["score"].get("side_table", False) != cabinet.side_table:
            raise ValueError("The Isaac table asset must match --angled")
        scene, _ = build_oem_scene(dam_xml=dam_xml, cabinet=cabinet, head=self._pending["q"][14:])
        self.model = scene.model
        self._base = scene.drive.start
        self._lift_steering = scene.drive.qi[:5]
        self._wheels = scene.drive.vi[5:]

    def _command(self, op, **args):
        # DynamicBackend consumes the action's own feedback on its next snapshot.
        reply = self._request(op, **args)
        if reply["step_id"] <= self.trace[-1]["step_id"]:
            raise RuntimeError(f"PhysX did not advance during {op}")
        self._pending = reply
        return reply

    def drive(self, vx, vy, wz, lift, n):
        return self._command("drive", vx=vx, vy=vy, wz=wz, lift=lift, n=n)["mobile"]

    def move(self, plan, *, grip):
        if grip is not None:
            raise ValueError("PhysX requires a separate gripper command")
        return self._command("move", q=plan.positions.tolist(), times=plan.timestamps.tolist(), grip=None)

    def gripper(self, arm, goal, *, speed, force):
        self._command("gripper", arm=arm, opening=goal, speed=speed, force=force)

    def wait(self, n):
        self._command("wait", n=n)

    def snapshot(self, data):
        reply = self._pending if self._pending is not None else self._request("state")
        self._pending = None
        step = reply["step_id"]
        if self.trace and step < self.trace[-1]["step_id"]:
            raise RuntimeError("PhysX step moved backwards")
        mobile = dict(reply["mobile"], base_pose=reply["base_pose"])
        data.time = reply.get("sim_time_s", step * 0.001)
        data.qpos[self._base : self._base + 7] = mobile["base_pose"]
        data.qpos[self._lift_steering] = [mobile["lift_m"], *mobile["steering_rad"]]
        data.qvel[self._wheels] = mobile["wheels_rad_s"]
        # The puck transform is private to the visual and collision copies.
        data.joint("red_block").qpos[:] = reply["puck"]
        openings = np.clip(reply["openings"], 0, 1).tolist()
        set_oem_pose(self.model, data, reply["q"], openings)
        frame = {k: v for k, v in reply.items() if k != "puck"}
        frame.update(mobile=mobile, openings=openings)
        for i, arm in enumerate(("left", "right")):
            frame[arm] = dict(contacts=reply["contacts"][i], pad_forces_n=reply["pad_forces_n"][i])
        if not self.trace or self.trace[-1]["step_id"] != step:
            self.trace.append(frame)
        return frame

    def close(self):
        # The RPC owner manages the remote process independently of the local renderer.
        pass


class IsaacBackend(DynamicBackend):
    """Same task tools, limits, trajectory timing and measured arrival checks."""

    mobile = True
    # Keep the wrist below the shelf lip during withdrawal.
    lift_offset_m = 0.040

    def _path(self, arm, pos, rot, path, fingers, gentle, *, seed=None):
        plan = super()._path
        start, _ = self._pose(self.data, arm)
        # Clear the near rim before descending. The tilted fingers can hit
        # the top during a diagonal entry even when the goal is reachable.
        if path == "line" and pos[2] < start[2] - 0.06 and np.linalg.norm(pos[:2] - start[:2]) > 0.05:
            for clearance in (0.035, 0.015, 0.008):
                above = pos + np.array([0.0, 0.0, clearance])
                try:
                    first, a = plan(arm, above, rot, path, fingers, gentle, seed=seed)
                    last, b = plan(arm, pos, rot, path, fingers, gentle, seed=first[-1])
                except _Unreachable:
                    continue
                return first + last[1:], a + b
        return plan(arm, pos, rot, path, fingers, gentle, seed=seed)

    def __init__(self, *, dam_xml, cabinet):
        self.driver = _PhysXDriver(dam_xml, cabinet)
        self._start_driver(15000)


def _score(cfg, final, trace):
    score = final.get("score")
    if not isinstance(score, dict) or type(score.get("success")) is not bool:
        raise RuntimeError("missing PhysX verdict")
    return dict(score, engine="Isaac Sim PhysX", renderer="MuJoCo")


def main(argv=None):
    return cabinet.main(
        argv,
        backend_factory=IsaacBackend,
        score=_score,
        record_name="isaac_cabinet",
        scene=Cabinet(mass=0.5, friction=0.25),
    )


if __name__ == "__main__":
    raise SystemExit(main())
