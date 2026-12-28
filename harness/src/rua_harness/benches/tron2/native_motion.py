"""Robot-only IK for native RGB-D targets. No scene, rendering or transport."""

import math
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from tron2_sim import NAMES, JointTrajectory, WristLimit
from tron2_sim.deployment import pose_matrix
from tron2_sim.mobile import MOBILE_NAMES
from tron2_sim.motion import finite_values
from tron2_sim.oem_camera import camera_pose_cv, camera_profile
from tron2_sim.oem_gripper import DEFAULT_ROOT, _compile, _model_tree, set_oem_pose
from tron2_sim.oem_mobile import attach_dam
from tron2_sim.reset import arm_limits

from ..pose import angles_of, rotation_of
from .backend import Backend, _arm, _Unreachable
from .dynamic import _intervals, _trajectory


def _boxes(model, data, ids, margin):
    rotation = data.geom_xmat[ids].reshape(-1, 3, 3)
    bounds = model.geom_aabb[ids]
    centres = data.geom_xpos[ids] + np.einsum("nij,nj->ni", rotation, bounds[:, :3])
    return centres, rotation, bounds[:, 3:] + margin


class _Robot(Backend):
    """Reuse the dual-arm bounded IK, collision checks and path interpolation."""

    def __init__(self, dam_xml):
        # Load the same optical mounts and wrist hardware as the Isaac export.
        # The planner uses FK only, without starting a renderer.
        tree = _model_tree(DEFAULT_ROOT, cameras=True, tabletop=False, dam_xml=dam_xml)
        attach_dam(tree, dam_xml)
        world = tree.find("worldbody")
        for child in list(world):
            if child.get("name") != "base_Link":
                world.remove(child)
        for side in "LR":
            ET.SubElement(tree.find("contact"), "exclude", body1="base_Link", body2=f"proximal_pitch_{side}_Link")
        # All targets and obstacle points are already expressed in base_Link.
        world.find("body").set("pos", "0 0 0")
        self._initialize(_compile(tree, cameras=False), 0)
        self.cloud = None
        self._planes = {}
        self.contact_zones = {}
        self.held_samples = {}
        self.colliders = np.flatnonzero(self._arm_body[self.model.geom_bodyid] & (self.model.geom_contype != 0))
        missing = {"D405_L", "D405_R", "plate_L", "plate_R"} - {self.model.geom(i).name for i in self.colliders}
        if missing:
            raise RuntimeError(f"missing wrist colliders in tron2-mani-sim: {sorted(missing)}")

    def _near_mesh(self, geom, points, margin):
        """Test local points against the same convex meshes as the OEM model."""
        m = self.model
        mesh = m.geom_dataid[geom]
        if mesh < 0:
            return True  # non-mesh primitive: keep the conservative box
        if mesh not in self._planes:
            start = m.mesh_vertadr[mesh]
            self._planes[mesh] = ConvexHull(m.mesh_vert[start : start + m.mesh_vertnum[mesh]]).equations
        planes = self._planes[mesh]
        for start in range(0, len(points), 32):
            distance = points[start : start + 32] @ planes[:, :3].T + planes[:, 3]
            if (distance.max(axis=1) <= margin).any():
                return True
        return False

    def _check(self, q, openings, *, translation=None):
        super()._check(q, openings)
        if self.cloud is None:
            return
        # Conservative oriented boxes around OEM collision meshes.
        margin = 0.003
        centres, rot, extents = _boxes(self.model, self._preview, self.colliders, margin)
        if translation is not None:
            centres += translation
        neighbours = self.cloud.query_ball_point(centres, np.linalg.norm(extents, axis=1))
        for i, indices in enumerate(neighbours):
            if indices:
                geom = self.colliders[i]
                if geom in self.held_samples:
                    indices = np.asarray(indices)[~self.held_samples[geom][indices]]
                points = self.cloud.data[indices]
                if geom in self.contact_zones:
                    centre, radius = self.contact_zones[geom]
                    points = points[np.linalg.norm(points - centre, axis=1) > radius]
                local = (points - centres[i]) @ rot[i]
                inside = local[(np.abs(local) <= extents[i]).all(axis=1)]
                if len(inside) and self._near_mesh(geom, inside + self.model.geom_aabb[geom, :3], margin):
                    raise _Unreachable("arm intersects RGB-D obstacle points")


class NativeMotion:
    """Plan one arm at a time while preserving the other seven measured joints."""

    def __init__(self, dam_xml):
        self._robot = robot = _Robot(dam_xml)
        model = robot.model
        self._mobile = model.jnt_qposadr[[model.joint(n).id for n in MOBILE_NAMES]]
        limits = model.jnt_range[[model.joint(n).id for n in NAMES]]
        self._limits, self._speeds = arm_limits(limits, dam_xml)
        robot._bounds[:, :, 0] = np.maximum(robot._bounds[:, :, 0], self._limits[:14, 0].reshape(2, 7))
        robot._bounds[:, :, 1] = np.minimum(robot._bounds[:, :, 1], self._limits[:14, 1].reshape(2, 7))
        self._pad = {arm: self._pad_centre(arm) for arm in ("left", "right")}
        self._ready = False

    def _pad_centre(self, arm):
        """Centre of the innermost open pad ridge relative to grasp30, tool axes."""
        robot = self._robot
        m, d = robot.model, robot.data
        site, rot = robot._pose(d, arm)
        side = "LR"[_arm(arm)]
        body = m.body(f"grasper_{side}_jaw_left_Link").id
        (g,) = np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))
        mesh = m.geom_dataid[g]
        start = m.mesh_vertadr[mesh]
        v = m.mesh_vert[start : start + m.mesh_vertnum[mesh]]
        verts = (v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - site) @ rot
        ridge = verts[verts[:, 1] < verts[:, 1].min() + 0.0001]
        self._half_gap = float(verts[:, 1].min())
        centre = (ridge.min(axis=0) + ridge.max(axis=0)) / 2
        centre[1] = 0
        return centre

    def _check_cameras(self, frames):
        """Check Isaac's OpenCV metadata against local FK at this exposure."""
        robot = self._robot
        cameras = camera_profile(robot.model)["cameras"]
        if self._world_base is None or frames.keys() != cameras.keys():
            raise ValueError("need base pose and all three cameras")
        for name, info in cameras.items():
            _, depth, k, transform = frames[name]
            expected = self._world_base @ camera_pose_cv(robot.model, robot.data, name)
            if (
                depth.shape[::-1] != tuple(info["image_size"])
                or k.shape != (3, 3)
                or transform.shape != (4, 4)
                or not np.allclose(k, info["camera_matrix"], rtol=0, atol=1e-6)
                or not np.allclose(transform, expected, rtol=0, atol=1e-6)
            ):
                raise ValueError(
                    f"{name} calibration mismatch: check TRON2_CAMERA_BUNDLE and Isaac camera_profile.json"
                )

    def update(self, state, *, frames=None):
        """Consume measured joints, openings and optional segmented obstacles in base metres."""
        self._ready = False
        base = state.get("base_pose")
        self._world_base = pose_matrix(base) if base is not None else None
        q = np.array(finite_values(state["q"], 16, "q"))
        openings = np.array(finite_values(state["openings"], 2, "openings"))
        if "mobile_q" in state:
            mobile = finite_values(state["mobile_q"], 9, "mobile_q")
        else:
            body = state["mobile"]
            mobile = finite_values([body["lift_m"], *body["steering_rad"], *([0.0] * 4)], 9, "mobile")
        cloud = np.asarray(state.get("obstacle_points_base", []), dtype=float)
        if cloud.size and (cloud.ndim != 2 or cloud.shape[1] != 3 or not np.isfinite(cloud).all()):
            raise ValueError("obstacle_points_base must be finite Nx3")
        robot = self._robot
        robot.cloud = cKDTree(cloud, copy_data=True) if cloud.size else None
        robot.contact_zones.clear()
        robot.held_samples.clear()
        robot._q, robot._openings = q, openings
        robot.data.qpos[self._mobile] = mobile
        set_oem_pose(robot.model, robot.data, q, openings)
        if frames is not None:
            self._check_cameras(frames)
        robot._preview.qpos[:] = robot.data.qpos
        self._ready = True

    def obstacles(self, frame, target=None):
        """Return Nx3 points in the exposure's base_Link, excluding the robot and optional target.

        Call update with the exposure's feedback first. T maps OpenCV to world;
        target is the visual top centre in world metres. Leave it unset to
        keep all observed non-robot geometry. Re-express the points
        in the current base frame if the chassis moves before planning.
        """
        from .native_vision import _geometry

        if not self._ready or self._world_base is None:
            raise ValueError("update with the exposure base_pose first")
        rgb, depth, k, transform = frame
        d, rays, origin = _geometry(depth, k, transform)
        if rgb.shape != (*d.shape, 3):
            raise ValueError("RGB and depth must be aligned")
        v, u = np.nonzero(np.isfinite(d) & (d > 0))
        if not len(u):
            raise ValueError("no valid depth")
        world = origin + (np.c_[u, v, np.ones(len(u))] @ rays.T) * d[v, u, None]
        if target is not None:
            target = np.array(finite_values(target, 3, "target"))
            # Estimate the visible top's radius within the measured jaw aperture.
            # An invalid/occluded target never clears a blind hole in the cloud.
            delta = world - target
            radius = np.linalg.norm(delta[:, :2], axis=1)
            near = (radius <= self._half_gap) & (np.abs(delta[:, 2]) < 0.003)
            if near.sum() >= 8 and radius[near].min() < 0.006:
                size = min(self._half_gap, np.quantile(radius[near], 0.99) + 0.003)
                world = world[(radius > size) | (delta[:, 2] > 0.003) | (delta[:, 2] < -size)]
        base = self._world_base
        points = (world - base[:3, 3]) @ base[:3, :3]
        points = points[np.linalg.norm(points, axis=1) <= 1.5]
        # Voxel sampling keeps thin edges while bounding tree query cost.
        _, unique = np.unique(np.floor(points / 0.004).astype(np.int32), axis=0, return_index=True)
        points = points[unique]
        robot = self._robot
        ids = np.arange(robot.model.ngeom)
        centres, rot, extents = _boxes(robot.model, robot.data, ids, 0.008)
        tree = cKDTree(points)
        visible = np.ones(len(points), dtype=bool)
        for i, indices in enumerate(tree.query_ball_point(centres, np.linalg.norm(extents, axis=1))):
            if indices:
                local = (points[indices] - centres[i]) @ rot[i]
                visible[np.asarray(indices)[(np.abs(local) <= extents[i]).all(axis=1)]] = False
        return points[visible]

    def tcp(self, arm="left"):
        """Measured grasp30 point in base_Link metres."""
        _arm(arm)
        if not self._ready:
            raise ValueError("update robot feedback before planning")
        return self._robot._pose(self._robot.data, arm)[0]

    def pad_center(self, arm="left"):
        """Measured midpoint of the two pad ridges in base_Link metres."""
        self.tcp(arm)
        xyz, axes = self._robot._pose(self._robot.data, arm)
        return xyz + axes @ self._pad[arm]

    @property
    def lift_range(self):
        return tuple(self._robot.model.joint("lift_Joint").range)

    def angles(self, arm):
        """Measured tool pitch, yaw and roll in degrees."""
        self.tcp(arm)
        return angles_of(self._robot._pose(self._robot.data, arm)[1])

    def plan_pad(self, arm, centre, angles):
        """Plan a direct move of the pad midpoint, without a pre-approach."""
        self.tcp(arm)
        xyz = np.asarray(centre) - rotation_of(*angles) @ self._pad[arm]
        pitch, yaw, roll = angles
        return self.plan(dict(arm=arm, xyz=xyz, pitch=pitch, yaw=yaw, roll=roll), approach=False)

    def account_for_contact(self, row):
        """A closed, loaded jaw may carry the surface between its own fingers.

        Keep those samples as obstacles to all other links. The exception only
        applies within one mechanical half-opening of the measured pad centre.
        It never identifies an object or changes a motion target.
        """
        r = self._robot
        r.contact_zones.clear()
        r.held_samples.clear()
        if not {"net_jaw_contacts_n", "requested_openings"} <= row.keys():
            return
        for i, arm in enumerate(("left", "right")):
            loads = row["net_jaw_contacts_n"][2 * i : 2 * i + 2]
            if min(loads) > 1.0 and row["requested_openings"][i] < row["openings"][i]:
                centre = self.pad_center(arm)
                for geom in r.colliders:
                    name = r.model.body(r.model.geom_bodyid[geom]).name
                    if name.startswith(f"grasper_{'LR'[i]}_jaw_"):
                        r.contact_zones[geom] = (centre, self._half_gap)

    def mark_held_samples(self, arm, mask):
        """A verified payload moves with its fingers. Keep it solid to all other links."""
        r = self._robot
        side = "LR"[_arm(arm)]
        if r.cloud is None or mask.shape != (len(r.cloud.data),) or mask.dtype != bool:
            raise ValueError("payload mask must match this exposure")
        jaws = [
            geom
            for geom in r.contact_zones
            if r.model.body(r.model.geom_bodyid[geom]).name.startswith(f"grasper_{side}_jaw_")
        ]
        if len(jaws) != 2:
            raise ValueError("need bilateral finger load")
        local = r.cloud.data[mask] - self.pad_center(arm)
        if np.any(np.linalg.norm(local, axis=1) > 1.6 * self._half_gap):
            raise ValueError("payload samples outside gripper")
        for geom in jaws:
            r.held_samples[geom] = mask.copy()

    def check_drive(self, translations):
        """Check both arms against measured points at successive chassis/torso offsets."""
        self.tcp()
        r = self._robot
        try:
            for offset in translations:
                r._check(r._q, r._openings, translation=offset)
        except _Unreachable as exc:
            raise ValueError(str(exc)) from exc

    def candidates(self, target_base_xyz, arm="left"):
        """Endpoint-feasible tilted grasps around a measured top surface, in degrees and metres."""
        self.tcp(arm)
        target = np.array(finite_values(target_base_xyz, 3, "target_base_xyz"))
        robot = self._robot
        index = _arm(arm)
        result = []
        for pitch in (45, 50, 55):
            for heading in (45, 55, 65):
                yaw = heading if index else -heading
                rot = rotation_of(pitch, yaw, 0)
                # Aim the jaw ridges 5 mm below the observed top surface.
                xyz = target - rot @ self._pad[arm] - [0, 0, 0.005]
                try:
                    q = robot._ik(arm, robot._q, xyz, rot)
                    robot._check(q, robot._openings)
                except _Unreachable:
                    continue
                wrist = robot._preview.body(f"wrist_roll_{'LR'[index]}_Link").xpos.copy()
                result.append(
                    dict(
                        arm=arm,
                        pitch=pitch,
                        yaw=yaw,
                        roll=0,
                        xyz=xyz.tolist(),
                        wrist_xyz=wrist.tolist(),
                        joint_travel_rad=float(np.linalg.norm(q - robot._q)),
                    )
                )
        return result

    def plan(self, candidate, *, approach=True) -> JointTrajectory:
        """Check an interpolated Cartesian move from the latest measured pose."""
        arm = candidate.get("arm", "left")
        start = self.tcp(arm)
        xyz = np.array(finite_values(candidate["xyz"], 3, "xyz"))
        angles = finite_values([candidate[k] for k in ("pitch", "yaw", "roll")], 3, "angles")
        rot = rotation_of(*angles)
        robot = self._robot
        try:
            robot._check(robot._q, robot._openings)
            knots = [robot._q]
            waypoints = [xyz]
            if approach and start[2] - xyz[2] > 0.06 and np.linalg.norm(start[:2] - xyz[:2]) > 0.05:
                waypoints.insert(0, xyz + [0, 0, 0.035])
            for point in waypoints:
                segment, _ = robot._path(arm, point, rot, "line", robot._openings, True, seed=knots[-1])
                knots.extend(segment[1:])
        except _Unreachable as exc:
            raise ValueError(str(exc)) from exc
        cost = 2 * math.ceil(max(_intervals(knots).sum() / 0.04, len(knots) - 1, 5))
        plan = _trajectory(knots, cost)
        plan.validate(self._limits, start_q=robot._q, velocity_limits=self._speeds)
        WristLimit().validate_path(plan)
        return plan
