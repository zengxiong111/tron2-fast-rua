"""ServoJ execution against the original TRON2 Arm plugin in an isolated guest."""

import math

import mujoco as mj
import numpy as np
from tron2_sim import JointTrajectory

from .backend import ARMS, PREPARE, Backend, _width


def _intervals(knots):
    # Each knot gets at least one publication, even during a near-stationary
    # part of a Cartesian path. Keep joint speeds below 0.8 rad/s.
    delta = np.abs(np.diff(np.asarray(knots)[:, :14], axis=0)).max(axis=1)
    return np.maximum(delta / 0.8, 0.04)


def _trajectory(knots, cost):
    dt = _intervals(knots)
    times = np.r_[0.0, np.cumsum(dt)]
    times *= cost * 0.04 / times[-1]
    return JointTrajectory(np.asarray(knots)[:, :14], times)


def _score(frame):
    """Only the task evaluator gets the object's ground-truth pose and forces."""
    initial = frame["initial_red_block_m"]
    final = frame["red_block_m"]
    lift = final[2] - initial[2]
    arm = frame.get("task_arm", "left")
    forces = frame[arm]["pad_forces_n"]
    hold = frame["continuous_hold_s"]
    return {
        "source": "mujoco_contacts",
        "success": bool(
            lift >= 0.060 and len(forces) == 2 and all(math.isfinite(f) and f > 0 for f in forces) and hold >= 0.5
        ),
        "initial_red_block_m": initial,
        "final_red_block_m": final,
        "lift_m": lift,
        f"{arm}_pad_forces_n": forces,
        "continuous_hold_s": hold,
        "physics_step": frame["step_id"],
        "sim_time_s": frame["sim_time_s"],
        "command_seq": frame["command_seq"],
    }


class DynamicBackend(Backend):
    """Plan on scratch data, never on the running controller's physics state."""

    dynamic = True
    initial_q = PREPARE

    def __init__(self, root=None, *, runtime=None, step_limit=15000, dam_xml=None, mirror=False, cabinet=None):
        from tron2_sim.oem_runtime import OEMRuntime

        if type(step_limit) is not int or step_limit < 1:
            raise ValueError("expected a positive step limit")
        self.mobile = dam_xml is not None
        rig = None

        def prepare(model):
            nonlocal rig
            rig = self._camera_rig(model, process=True)

        opts = {"dam_xml": dam_xml, "prepare_model": prepare, "mirror": mirror}
        if cabinet is not None:
            opts["cabinet"] = cabinet
        try:
            self.driver = OEMRuntime(root, runtime=runtime, initial_q=self.initial_q, **opts)
        except BaseException:
            if rig is not None:
                rig.close()
            raise
        self._start_driver(step_limit, rig)

    def _start_driver(self, step_limit, rig=None):
        """Attach the planning copy to an initialized physics driver."""
        self.motions = []
        self._closed = False
        self._failure = None
        try:
            self._initialize(self.driver.model, step_limit)
            self._rig = rig
            self._block = self.model.geom("red_block").id
            self._pads = {
                self.model.geom(f"grasper_{side}_jaw_{finger}_Link").id
                for side in ("L", "R")
                for finger in ("left", "right")
            }
            self._observe()
        except BaseException:
            if rig is not None:
                rig.close()
            self.driver.close()
            raise

    def _observe(self):
        if self._closed:
            return
        self._feedback = frame = self.driver.snapshot(self.data)
        self._q = np.asarray(frame["q"])
        self._openings = np.clip(frame["openings"], 0, 1)
        # The cube can move independently between actions. The planner only
        # reads a copy of its current pose and never writes to the living scene.
        self._preview.qpos[:] = self.data.qpos
        self._payload = None
        for arm in ARMS:
            if all(force > 0 for force in frame[arm]["pad_forces_n"]):
                site = self.data.site(f"grasp30_{arm}")
                cube = self.data.body("red_block")
                inv = site.xmat.reshape(3, 3).T
                self._payload = (arm, inv @ (cube.xpos - site.xpos), inv @ cube.xmat.reshape(3, 3))
                break

    def _preview_payload(self):
        # For collision checks only, predict where a non-slipping load would be
        # along the path. The simulation uses free dynamics, including slip.
        if self._payload is None:
            return None
        arm, offset, orientation = self._payload
        d = self._preview
        site = d.site(f"grasp30_{arm}")
        rot = site.xmat.reshape(3, 3)
        pose = d.joint("red_block").qpos
        pose[:3] = site.xpos + rot @ offset
        mj.mju_mat2Quat(pose[3:], (rot @ orientation).ravel())
        mj.mj_forward(self.model, d)
        return self._block

    def drive(self, vx, vy, wz, lift, n):
        if not self.mobile or type(n) is not int or not 1 <= n <= 100:
            raise ValueError("expected DAM and 1..100 intervals")
        self._check_budget(n + 20)
        result = self.driver.drive(vx, vy, wz, lift, n)
        self.step += n + 20
        self._frames = None
        self._observe()
        return result

    def state(self):
        self._observe()
        state = super().state()
        if self.mobile:
            base = self.data.body("base_Link")
            table = self.data.geom("table")
            state["table_z"] = float((table.xpos[2] + self.model.geom("table").size[2] - base.xpos[2]) / base.xmat[8])
            state["mobile"] = self._feedback["mobile"]
        for i, arm in enumerate(ARMS):
            state[arm]["contacts"] = self._feedback[arm]["contacts"]
            state[arm]["opening"] = float(self._openings[i])
        return state

    def _capture_step(self):
        return self._feedback["step_id"]

    def frames(self):
        # Physics continues even if the agent has not spent an action step.
        self._frames = None
        return super().frames()

    def _pad_contact(self, contact):
        # Only the four distal jaw meshes may touch the movable target.
        # Table, arm, wrist, fixed obstacle and self-collisions remain checked.
        a, b = contact.geom
        return (a == self._block and b in self._pads) or (b == self._block and a in self._pads)

    def _cost(self, knots, n, gentle):
        steps = math.ceil(max(_intervals(knots).sum() / 0.04, n, 5))
        return steps * (2 if gentle else 1)

    def _commit(self, knots, fingers, cost, *, grip=None):
        self._check_budget(cost)
        if knots is not None:
            plan = _trajectory(knots, cost)
            result = self.driver.move(plan, grip=grip)
            self.motions.append(result["motion"])
        elif grip is not None:
            arm, goal, speed, force = grip
            self.driver.gripper(arm, goal, speed=speed, force=force)
        else:
            self.driver.wait(cost)
        self.step += cost
        self._frames = None
        self._observe()

    def goto(self, *args, **kwargs):
        move = super().goto(*args, **kwargs)
        if move.moved and not move.dry_run:
            move.reached = bool(move.err_mm <= 10 and move.err_deg <= 3)
        return move

    def home(self, arm="both"):
        result = super().home(arm)
        state = self.state()
        for name in result.arms:
            result.arms[name] = state[name]["home_dist_m"] * 1000, state[name]["home_turn_deg"]
        return result

    def gripper(self, arm, opening, *, speed=50, force=50):
        result = super().gripper(arm, opening, speed=speed, force=force)
        result.opening = float(self._openings[ARMS.index(arm)])
        result.width_m = _width(result.opening)
        result.notes = ["Simulated finger speed and torque limits. Check both contacts before lifting."]
        return result

    def evaluation(self):
        if self._failure is not None:
            return {"source": "controller_fault", "success": False, "error": self._failure}
        self._observe()
        return _score(self._feedback)

    def close(self):
        if self._closed:
            return
        try:
            try:
                self._observe()
            finally:
                self._closed = True
                try:
                    self.driver.close()
                finally:
                    super().close()
        except Exception as exc:
            # Episode closes the host before reading the score and may absorb
            # teardown errors. Never grade a stale successful hold after a fault.
            self._failure = str(exc)
            raise
