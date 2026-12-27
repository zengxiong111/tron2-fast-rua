"""Dual-arm MuJoCo kinematic preview for the TRON2 six-chapter Harness.

Only the host imports this module. No hardware transport, live controller,
contact dynamics, task oracle or implicit fallback to another robot.
"""

from __future__ import annotations

import math

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from tron2_sim import NAMES, MuJoCoRGBD
from tron2_sim.motion import finite_values
from tron2_sim.oem_gripper import DEFAULT_ROOT, load_oem_model, measure_gripper, set_oem_pose

from ...kernel.host import CallFailed
from ...motion.driver import GRIP_ACTIONS, MotionError, parse_opening
from ...robot.results import Grip, Homing, Move, Waited
from ..pose import angles_of, rotation_of, shown_angles, turn_deg
from .vision import camera_capture

# Fast-RUA-TRON2 67b8b5f: native_actions.PREPARE, real_session._SDK_FROM_RUA_TOOL.
ARMS = ("left", "right")
PREPARE = (
    0.026899,
    0.2612,
    -0.02709991,
    -1.5477003,
    0.265,
    0.0180999,
    -0.0614999,
    0.008999,
    -0.269,
    0.02069998,
    -1.5567001,
    -0.254,
    -0.02309972,
    0.06469989,
)
SDK_FROM_TOOL = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
CAMERAS = ("head", "left_wrist", "right_wrist")


def _arm(arm):
    if not isinstance(arm, str) or arm not in ARMS:
        raise ValueError("Use arm='left' or arm='right'")
    return ARMS.index(arm)


def _opening(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("expected 'open', 'close' or a numeric opening in 0..1")
    try:
        return round(100 * parse_opening(value)) / 100
    except MotionError as exc:
        raise ValueError(str(exc)) from exc


def _width(opening):
    # Same nominal pad calibration as native_actions.width, independent of mesh distance.
    return float(np.interp(opening, [0, 0.5, 0.6, 0.8, 0.94, 1.0], [0, 0.0425, 0.0511, 0.068, 0.0793, 0.084]))


class _Unreachable(Exception):
    pass


class Backend:
    """Plan with a private MjData and commit only fully checked trajectories."""

    def __init__(self, root=None, *, step_limit=15000):
        if type(step_limit) is not int or step_limit < 1:
            raise ValueError("expected a positive step limit")
        self._initialize(load_oem_model(root or DEFAULT_ROOT, cameras=True, tabletop=True), step_limit)

    def _initialize(self, m, step_limit):
        self.model = m
        self.data, self._preview = mj.MjData(m), mj.MjData(m)
        self.step, self.step_limit = 0, step_limit
        self._q = np.array((*PREPARE, 0.78, 0.0))
        self._openings = np.ones(2)
        self._goals = [None, None]
        self._settings = [None, None]
        self._rig = self._frames = None
        self._camera_log = None
        self._joints = np.array([m.joint(name).id for name in NAMES[:14]]).reshape(2, 7)
        self._bounds = m.jnt_range[self._joints].copy()
        # Deployment IK has narrower shoulder roll limits than this MJCF.
        self._bounds[:, 1] = [[-0.15, 2.96706], [-2.96706, 0.15]]
        self._arm_body = np.zeros(m.nbody, dtype=bool)
        for body in range(1, m.nbody):
            self._arm_body[body] = self._arm_body[m.body_parentid[body]] or m.body(body).name in (
                "proximal_pitch_L_Link",
                "proximal_pitch_R_Link",
            )
        set_oem_pose(m, self.data, self._q, self._openings)
        self._home = [self._pose(self.data, arm) for arm in ARMS]
        self._asked = [shown_angles(r) for _, r in self._home]

    @staticmethod
    def _pose(data, arm):
        base, site = data.body("base_Link"), data.site(f"grasp30_{arm}")
        rinv = base.xmat.reshape(3, 3).T
        return rinv @ (site.xpos - base.xpos), rinv @ site.xmat.reshape(3, 3) @ SDK_FROM_TOOL

    def state(self):
        state = dict(
            step=self.step,
            step_limit=self.step_limit,
            table_z=-0.48,
            head=dict(joint_names=NAMES[14:], joints_rad=self._q[14:].tolist()),
        )
        for i, arm in enumerate(ARMS):
            info = measure_gripper(self.data, arm)
            pos, rot = self._pose(self.data, arm)
            home, start = self._home[i]
            state[arm] = dict(
                tcp_m=pos.tolist(),
                pitch_yaw_roll_deg=shown_angles(rot),
                quaternion_wxyz=info["quaternion_wxyz"],
                joints_rad=tuple(self._q[7 * i : 7 * i + 7].tolist()),
                opening=info["opening"],
                width_m=_width(info["opening"]),
                requested_opening=self._goals[i],
                holding=False if self._goals[i] == 1.0 else None,
                home_dist_m=float(np.linalg.norm(pos - home)),
                home_turn_deg=turn_deg(rot, start),
                carry_estimates=[],
                mesh_gap_m=info["mesh_gap_m"],
                sdk_tcp_m=info["sdk_tcp_m"],
                gripper_settings=self._settings[i].copy() if self._settings[i] else None,
            )
        return state

    def _capture_step(self):
        return self.step

    def record_cameras(self, rec):
        """Use the compiled model's profile, even if CLI environment overrides have expired."""
        from tron2_sim.oem_camera import camera_profile

        rec.write_json("camera_profile.json", camera_profile(self.model))
        self._camera_log = rec.event
        self._frames = None

    @staticmethod
    def _camera_rig(model, *, process=False):
        return MuJoCoRGBD(
            model,
            joints=NAMES[:14],
            tcp_sites=("grasp30_left", "grasp30_right"),
            width=640,
            height=480,
            process=process,
        )

    def frames(self):
        if self._frames is None:
            if self._rig is None:
                self._rig = self._camera_rig(self.model)
            state = self.state()
            observation = self._rig.try_capture(
                self.data,
                episode_id=0,
                step_id=self._capture_step(),
                left_gripper=state["left"],
                right_gripper=state["right"],
            ).result()
            base = self.data.body("base_Link")
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = base.xmat.reshape(3, 3), base.xpos
            frames = {name: observation.camera_in_base(name, T) for name in CAMERAS}
            if self._camera_log is not None:
                self._camera_log(camera_capture(self.step, observation, T, frames))
            self._frames = frames
        return self._frames

    def close(self):
        if self._rig is not None:
            self._rig.close()
            self._rig = None
        self._frames = None
        self._camera_log = None

    def _observe(self):
        """Dynamic hosts copy the current plant state before planning."""

    def _preview_payload(self):
        """Hook for a held object in the private collision model."""
        return None

    def _pad_contact(self, contact):
        return False

    def _check(self, q, openings):
        for angles, bounds in zip(q[:14].reshape(2, 7), self._bounds):
            if (
                np.any(angles < bounds[:, 0])
                or np.any(angles > bounds[:, 1])
                or abs(angles[5]) + abs(angles[6]) > math.pi / 2 - 0.03
            ):
                raise _Unreachable("joint or coupled wrist limit")
        set_oem_pose(self.model, self._preview, q, openings)
        payload = self._preview_payload()
        for contact in self._preview.contact:
            bodies = self.model.geom_bodyid[contact.geom]
            moving = self._arm_body[bodies].any() or (payload is not None and payload in contact.geom)
            if contact.dist < -0.0001 and moving and not self._pad_contact(contact):
                names = [self.model.geom(g).name or self.model.body(b).name for g, b in zip(contact.geom, bodies)]
                raise _Unreachable(f"collision between {names[0]} and {names[1]}")

    def _ik(self, arm, seed, xyz, rot):
        """Bounded joint IK, warm-started at the preceding waypoint."""
        m, d, i = self.model, self._preview, _arm(arm)
        set_oem_pose(m, d, seed, self._openings)
        indices = m.jnt_qposadr[self._joints[i]]
        low, high = self._bounds[i].T

        def residual(q):
            d.qpos[indices] = q
            mj.mj_fwdPosition(m, d)
            point, current = self._pose(d, arm)
            # A small interior margin helps avoid settling just beyond the
            # controller's coupled limit. _check also enforces it on every sample.
            excess = max(0.0, abs(q[5]) + abs(q[6]) - (math.pi / 2 - 0.031))
            rotation_error = Rotation.from_matrix(rot @ current.T).as_rotvec()
            return np.r_[point - xyz, 0.2 * rotation_error, excess]

        solution = least_squares(residual, d.qpos[indices], bounds=(low, high), max_nfev=60)
        if np.linalg.norm(solution.fun[:3]) > 0.0002 or np.linalg.norm(solution.fun[3:6]) > 0.0004:
            raise _Unreachable("IK did not converge within the arm limits")
        result = seed.copy()
        result[i * 7 : i * 7 + 7] = solution.x
        return result

    def _path(self, arm, pos, rot, path, fingers, gentle, *, seed=None):
        initial = self._q if seed is None else seed
        set_oem_pose(self.model, self._preview, initial, self._openings)
        start, before = self._pose(self._preview, arm)
        delta = Rotation.from_matrix(rot @ before.T).as_rotvec()
        if np.any(abs(pos - start) > 2):
            raise _Unreachable("target outside the preview workspace")
        n = max(1, math.ceil(np.linalg.norm(pos - start) / 0.008), math.ceil(np.linalg.norm(delta) / 0.06))
        knots = [initial]
        q, last_fingers = initial, self._openings
        for j in range(1, n + 1) if path == "line" else (n,):
            t = j / n
            target = self._ik(arm, q, start + t * (pos - start), Rotation.from_rotvec(t * delta).as_matrix() @ before)
            next_fingers = self._openings + t * (fingers - self._openings)
            self._segment(q, target, last_fingers, next_fingers)
            q, last_fingers = target, next_fingers
            knots.append(q)
        return knots, self._cost(knots, n, gentle)

    def _cost(self, knots, n, gentle):
        steps = max(n, math.ceil(abs(knots[-1] - knots[0]).max() / 0.04))
        return steps * (2 if gentle else 1)

    def _segment(self, q0, q1, a, b):
        n = max(1, math.ceil(abs(q1 - q0).max() / 0.02), math.ceil(abs(b - a).max() / 0.025))
        for i in range(1, n + 1):
            t = i / n
            self._check((1 - t) * q0 + t * q1, (1 - t) * a + t * b)

    def _check_budget(self, cost):
        if self.step + cost > self.step_limit:
            raise CallFailed("NotExecuted", f"Need {cost} steps, {self.step_limit - self.step} left.")

    def _commit(self, knots, fingers, cost, *, grip=None):
        self._check_budget(cost)
        q = knots[-1] if knots else self._q
        self.step += cost
        self._q, self._openings = q, fingers
        self.data.time = 0.04 * self.step
        set_oem_pose(self.model, self.data, q, fingers)
        self._frames = None

    def goto(
        self,
        arm,
        xyz=None,
        *,
        by=None,
        pitch=None,
        yaw=None,
        roll=None,
        grip=None,
        path="auto",
        dry_run=False,
        contact=False,
        gentle=False,
    ):
        i = _arm(arm)
        if path not in ("auto", "line", "swing") or any(type(x) is not bool for x in (dry_run, contact, gentle)):
            raise ValueError("expected auto/line/swing and boolean dry_run, contact and gentle")
        if contact:
            raise ValueError("contact=True is unavailable for this backend")
        self._observe()
        pos, before = self._pose(self.data, arm)
        target = pos.copy() if xyz is None else np.array(finite_values(getattr(xyz, "xyz", xyz), 3, "xyz"))
        if by is not None:
            target += finite_values(by, 3, "by")
        supplied = pitch, yaw, roll
        angles = finite_values([old if new is None else new for old, new in zip(self._asked[i], supplied)], 3, "angles")
        if all(v is None for v in supplied):
            rot, angles = before, angles_of(before)
        else:
            rot = rotation_of(*angles)
        fingers = self._openings.copy()
        if grip is not None:
            fingers[i] = _opening(grip)
        result = Move(
            arm,
            False,
            False,
            tuple(target),
            tuple(angles),
            tuple(pos),
            shown_angles(before),
            dry_run=dry_run,
            steps_left=self.step_limit - self.step,
        )
        for route in ("line", "swing") if path == "auto" else (path,):
            try:
                knots, cost = self._path(arm, target, rot, route, fingers, gentle)
            except _Unreachable as exc:
                reason = str(exc)
                continue
            break
        else:
            if dry_run:
                result.notes.append(reason)
                return result
            raise CallFailed("NotExecuted", reason)
        result.reached, result.path = True, route
        result.steps = max(cost, GRIP_ACTIONS if grip is not None else 0)
        if dry_run:
            return result
        self._commit(knots, fingers, result.steps, grip=None if grip is None else (arm, float(fingers[i])))
        self._asked[i] = angles
        if grip is not None:
            self._goals[i], self._settings[i] = float(fingers[i]), {"speed": 50, "force": 50}
        reached, actual = self._pose(self.data, arm)
        result.at, result.angles = tuple(reached), shown_angles(actual)
        result.err_mm, result.err_deg = 1000 * float(np.linalg.norm(reached - target)), turn_deg(actual, rot)
        result.moved, result.steps_left = True, self.step_limit - self.step
        return result

    def gripper(self, arm, opening, *, speed=50, force=50):
        i = _arm(arm)
        if any(type(v) is not int or not 0 <= v <= 100 for v in (speed, force)):
            raise ValueError("speed and force must be OEM integers in 0..100")
        goal = _opening(opening)
        self._observe()
        fingers = self._openings.copy()
        fingers[i] = goal
        try:
            self._segment(self._q, self._q, self._openings, fingers)
        except _Unreachable as exc:
            raise CallFailed("NotExecuted", str(exc)) from exc
        self._commit(None, fingers, GRIP_ACTIONS, grip=(arm, goal, speed, force))
        self._goals[i], self._settings[i] = goal, {"speed": speed, "force": force}
        return Grip(
            arm,
            goal,
            _width(goal),
            False if goal == 1 else None,
            steps=GRIP_ACTIONS,
            goal=goal,
            steps_left=self.step_limit - self.step,
            notes=[f"Preview only. Speed {speed} and force {force} recorded, no force simulation."],
        )

    def home(self, arm="both"):
        selected = ARMS if arm == "both" else (ARMS[_arm(arm)],)
        self._observe()
        q = self._q.copy()
        for a in selected:
            i = _arm(a)
            q[7 * i : 7 * i + 7] = PREPARE[7 * i : 7 * i + 7]
        knots = [self._q, q]
        cost = self._cost(knots, 0, False)
        try:
            self._segment(self._q, q, self._openings, self._openings)
        except _Unreachable:
            # Direct joint interpolation can cross the two hands. Try each
            # Cartesian return separately and check the final elbow posture.
            seed, knots, cost = self._q, [self._q], 0
            try:
                for a in selected:
                    i = _arm(a)
                    sl = slice(7 * i, 7 * i + 7)
                    if np.array_equal(seed[sl], q[sl]):
                        continue
                    partial, steps = self._path(a, *self._home[i], "line", self._openings, False, seed=seed)
                    waypoint = partial[-1]
                    seed = waypoint.copy()
                    seed[sl] = q[sl]
                    self._segment(waypoint, seed, self._openings, self._openings)
                    knots.extend([*partial[1:], seed])
                    cost += steps + self._cost([waypoint, seed], 0, False)
            except _Unreachable as exc:
                raise CallFailed("NotExecuted", str(exc)) from exc
        self._commit(knots, self._openings, cost)
        for a in selected:
            self._asked[_arm(a)] = shown_angles(self._home[_arm(a)][1])
        return Homing({a: (0.0, 0.0) for a in selected}, steps=cost, steps_left=self.step_limit - self.step)

    def wait(self, n):
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 1 <= n <= 200:
            raise ValueError("wait(n) expects a whole number of steps, 1..200")
        self._commit(None, self._openings, int(n))
        return Waited(int(n), steps_left=self.step_limit - self.step)
