"""Fixed RGB-D pickup policy. Use only calls available through the robot proxy."""

import numpy as np

from ...runtime.episode import Settings
from ...runtime.records import Records
from .proxy import Robot

TASK = "Pick up the red cube with the left gripper and keep it at least 6 cm above its initial height for 0.5 s."


def locate_red(robot):
    rgb = robot.image("head").astype(int)
    pixels = np.argwhere(rgb[..., 0] - rgb[..., 1:].max(axis=2) > 100)
    if not len(pixels):
        raise RuntimeError("red cube not visible")
    v, u = np.median(pixels, axis=0).astype(int)
    spot = robot.to_world("head", (int(u), int(v)))
    if spot.xyz is None:
        raise RuntimeError("no valid depth for red cube")
    return list(spot.xyz)


def _placement(held, carried, final, target):
    """Score the extra transport and release after the pickup policy has finished."""
    goal = np.array(target)
    at_height = np.asarray(carried["final_red_block_m"])
    resting = np.asarray(final["final_red_block_m"])
    carry_error = float(np.linalg.norm(at_height[:2] - goal[:2]))
    place_error = float(np.linalg.norm(resting - goal))
    held_through_carry = carried["continuous_hold_s"] + 0.001 >= (
        held["continuous_hold_s"] + carried["sim_time_s"] - held["sim_time_s"]
    )
    return dict(
        source="mujoco_pick_place",
        success=bool(
            held["success"]
            and carried["success"]
            and held_through_carry
            and carry_error < 0.01
            and place_error < 0.01
            and abs(final["lift_m"]) < 0.001
            and not any(final["left_pad_forces_n"])
        ),
        pickup=held,
        carry=carried,
        release=final,
        target_center_m=target,
        carry_error_m=carry_error,
        placement_error_m=place_error,
        held_through_carry=held_through_carry,
    )


def pickup(session, out, *, open_gripper=False, place=False):
    """Use the same dispatch, image projection, motion planner and scorer as an episode."""
    rec = Records(out, session.info, name="tron2_pickup")
    backend = session.backend
    actions = {}
    surface = None
    try:
        session.open(Settings(), rec, lambda kind, image, caption: rec.frames(kind, {"all": image}))
        robot = Robot(session.dispatch)

        def stage(label, result):
            actions[label] = vars(result)
            rec.event(dict(stage=label, result=vars(result)))
            rec.frames(label, session.frames())
            print(label, result, flush=True)

        def move(label, target, *, gentle=False):
            options = dict(pitch=90, yaw=-90, roll=0, path="line", gentle=gentle)
            check = robot.goto("left", target, dry_run=True, **options)
            if not check.ok:
                raise RuntimeError(f"{label} preflight failed: {check}")
            actual = robot.goto("left", target, **options)
            stage(label, actual)
            if not actual.ok:
                raise RuntimeError(f"{label} missed its target: {actual}")

        rec.frames("start", session.frames())
        surface = locate_red(robot)
        print("surface", surface, flush=True)
        x, y, z = surface
        move("hover", [x, y, z + 0.100])
        move("descend", [x, y, z - 0.005], gentle=True)
        mode = "open" if open_gripper else "close"
        stage(mode, robot.gripper("left", mode))
        if not open_gripper and robot.state().left["contacts"] != 2:
            raise RuntimeError("both jaws must contact the cube before lifting")
        move("lift", [x, y, z + 0.100], gentle=True)
        stage("hold", robot.wait(20))
        if place:
            # Take private measurements for later scoring. No controller target
            # or branch depends on object truth or the reward.
            held = backend.evaluation()
            target = [x, y + 0.08, z - 0.02]
            move("carry", [x, y + 0.08, z + 0.100], gentle=True)
            carried = backend.evaluation()
            if robot.state().left["contacts"] != 2:
                raise RuntimeError("lost finger contact in transit")
            move("lower", [x, y + 0.08, z - 0.002], gentle=True)
            stage("release", robot.gripper("left", "open"))
            move("retreat", [x, y + 0.08, z + 0.100])
            stage("settle", robot.wait(15))
        backend.close()
        report = dict(
            session.report(None),
            **session.verdict,
            actions=actions,
            surface_m=surface,
            motions=backend.motions,
            policy="rgbd_open_control" if open_gripper else "rgbd_pickup",
        )
        if place:
            evaluation = _placement(held, carried, report["evaluation"], target)
            report.update(evaluation=evaluation, success=evaluation["success"], policy="rgbd_pick_place")
        passed = report["success"]
        if open_gripper:
            evaluation = report["evaluation"]
            passed = (
                not passed
                and abs(evaluation["lift_m"]) < 0.001
                and not any(evaluation["left_pad_forces_n"])
                and all(
                    abs(row["red_block_m"][2] - row["initial_red_block_m"][2]) < 0.001
                    and not any(row["left"]["pad_forces_n"])
                    for row in backend.driver.trace
                )
            )
        rec.write_json("result.json", dict(report, check_passed=passed))
        return rec.dir, passed
    except Exception as exc:
        rec.write_json(
            "result.json",
            dict(success=False, error=str(exc), actions=actions, surface_m=surface, motions=backend.motions),
        )
        raise
    finally:
        try:
            session.close()
        finally:
            rec.write_json("trace.json", backend.driver.trace)
            rec.close()
