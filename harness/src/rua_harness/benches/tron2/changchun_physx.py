"""Export an independent Changchun PhysX stage and exercise Mani-Sim's DAM arm guest.

Run as a Harness module with --dam-xml and --out from an environment with
Mani-Sim's examples and usd-core. Copy cabinet.usdc and start.json beside
robot.usdc, dam.xml, Mani-Sim examples/isaac_full.py and this file. From that
directory use Isaac Sim 5.1 Python on this file with --gpu N --steps 500.
TRON2_RUNTIME, PYTHONPATH and QEMU follow Mani-Sim's native Isaac setup.
"""

import argparse
import json
import os
from pathlib import Path


def initial_q(prepare):
    q = list(prepare)
    if len(q) != 14:
        raise ValueError("expected two seven-axis arms")
    q[0] = q[7] = 0.52
    return tuple(q)


def prepare(folder, dam_xml):
    import mujoco as mj
    import numpy as np
    from examples.cabinet_usd import export
    from tron2_sim.oem_camera import camera_profile
    from tron2_sim.oem_dynamics import build_oem_scene
    from tron2_sim.oem_runtime import PREPARE
    from tron2_sim.reset import ResetSpec

    from .camera_options import camera_selection
    from .changchun import Station

    class Rack(Station):
        def geometry(self):
            # MuJoCo accepts jaw-1, USD prim names cannot contain a hyphen.
            return [(n.replace("-", "_"), *v) for n, *v in super().geometry()]

    cfg = Rack(upper_pitch=0.24, lower_pitch=0.20)
    export(folder, cfg)
    with camera_selection("nominal"):
        adapter, _ = build_oem_scene(dam_xml=dam_xml)
        cameras = camera_profile(adapter.model)["cameras"]
    q = initial_q(PREPARE)
    adapter.set_initial_state(ResetSpec(arm_q=q, head_q=adapter.fixed_head))
    m, d = adapter.model, adapter.data
    mj.mj_forward(m, d)
    links = {m.body(i).name: [*d.xpos[i], *d.xquat[i]] for i in range(1, m.nbody)}
    # The fixed head links are merged into base_Link in the PhysX articulation.
    for name, info in cameras.items():
        parent = "base_Link" if name == "head" else info["parent_link"]
        body = d.body(parent)
        cam = d.cam(info["name"])
        t = np.eye(4)
        inv = body.xmat.reshape(3, 3).T
        t[:3, :3] = inv @ cam.xmat.reshape(3, 3)
        t[:3, 3] = inv @ (cam.xpos - body.xpos)
        info.update(parent=parent, transform=t.T.tolist())
    (folder / "start.json").write_text(json.dumps(dict(arms=q, links=links, center=cfg.center, cameras=cameras)))


def build(world, start):
    from math import degrees

    from isaac_full import JAWS, NAMES, PUCK, ROOT, STROKE
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    stage = world.stage
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
    for path, file in [(ROOT, "robot.usdc"), ("/World/Rack", "cabinet.usdc")]:
        stage.DefinePrim(path, "Xform").GetReferences().AddReference(str(Path(file).resolve()))
    for body in stage.GetPrimAtPath(ROOT).GetChildren():
        if body.HasAPI(UsdPhysics.RigidBodyAPI):
            p = start["links"][body.GetName()]
            body.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*p[:3]))
            body.GetAttribute("xformOp:orient").Set(Gf.Quatf(*p[3:]))
    for name, info in start["cameras"].items():
        cam = UsdGeom.Camera.Define(stage, ROOT + "/" + info["parent"] + "/" + name)
        k = info["camera_matrix"]
        width, height = info["image_size"]
        cam.CreateFocalLengthAttr(16.0)
        cam.CreateHorizontalApertureAttr(16 * width / k[0][0])
        cam.CreateVerticalApertureAttr(16 * height / k[1][1])
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 50))
        cam.AddTransformOp().Set(Gf.Matrix4d(info["transform"]))

    for name, value in zip(NAMES[:14], start["arms"], strict=True):
        joint = stage.GetPrimAtPath(ROOT + "/joints/" + name)
        PhysxSchema.JointStateAPI.Apply(joint, "angular").CreatePositionAttr(degrees(value))
    for name in JAWS:
        joint = stage.GetPrimAtPath(ROOT + "/joints/" + name + "_Joint")
        PhysxSchema.JointStateAPI.Apply(joint, "linear").CreatePositionAttr(STROKE)
    ground = UsdGeom.Cube.Define(stage, "/World/Floor")
    ground.CreateSizeAttr(1.0)
    ground.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.025))
    ground.AddScaleOp().Set(Gf.Vec3f(10, 10, 0.05))
    ground.CreateDisplayColorAttr([Gf.Vec3f(0.33, 0.37, 0.43)])
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.MaterialAPI) and str(prim.GetPath()).startswith("/World/Rack/"):
            PhysxSchema.PhysxMaterialAPI.Apply(prim).CreateFrictionCombineModeAttr("min")
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            api.CreateContactOffsetAttr(0.0005)
            api.CreateRestOffsetAttr(0.0)
    for name in JAWS:
        link = stage.GetPrimAtPath(ROOT + "/" + name + "_Link")
        PhysxSchema.PhysxContactReportAPI.Apply(link).CreateThresholdAttr(0.0)
    puck = stage.GetPrimAtPath(PUCK)
    if not puck.HasAPI(UsdPhysics.RigidBodyAPI) or UsdPhysics.MassAPI(puck).GetMassAttr().Get() != 1:
        raise ValueError("expected free 1 kg disc")
    if not stage.Flatten(addSourceFileComment=False).Export("changchun.usdc"):
        raise OSError("could not export scene")


def run(steps):
    import numpy as np
    from isaac_full import PREPARE, Plant, ResetSpec, VMPool
    from isaacsim.core.api import World

    start = json.loads(Path("start.json").read_text())
    q = initial_q(PREPARE)
    np.testing.assert_allclose(start["arms"], q)
    world = World(stage_units_in_meters=1.0, physics_dt=0.001, rendering_dt=0.02, device="cpu", backend="numpy")
    world.get_physics_context().set_solver_type("PGS")
    build(world, start)
    world.reset()
    runtime = Path(os.environ["TRON2_RUNTIME"]).resolve()
    plant = Plant(world, runtime)
    np.testing.assert_allclose(plant.q[plant.indices], q, atol=1e-4)
    with VMPool(runtime=runtime) as pool, pool.attach(plant) as session, Path("hold.jsonl").open("w") as trace:
        plant.trace = trace
        plant.session = session
        session.begin_episode(initial=ResetSpec(arm_q=q, head_q=plant.fixed_head))
        plant.advance(steps)
        state = plant.snapshot()
    np.testing.assert_allclose(state["puck"][:3], start["center"], atol=0.002)
    error = float(np.max(np.abs(np.array(state["q"][:14]) - q)))
    if not np.isfinite(error) or error > 0.03 or state["step_id"] != steps:
        raise ValueError("arm hold failed")
    report = dict(
        steps=steps,
        mass_kg=1.0,
        puck=state["puck"],
        arm_error_rad=error,
        base_pose=state["base_pose"],
        joints=state["q"],
        jaws=state["jaws_m"],
    )
    Path("hold.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("PHYSX_OK", report, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("."))
    p.add_argument("--dam-xml", type=Path)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--steps", type=int, default=500)
    args = p.parse_args()
    if args.dam_xml:
        return prepare(args.out, args.dam_xml)
    if args.steps <= 0:
        p.error("steps must be positive")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    from isaacsim import SimulationApp

    app = SimulationApp(
        dict(
            headless=True,
            active_gpu=args.gpu,
            physics_gpu=0,
            multi_gpu=False,
            disable_viewport_updates=True,
            limit_cpu_threads=4,
        )
    )
    try:
        run(args.steps)
    except BaseException:
        import traceback

        traceback.print_exc()
        app.close(skip_cleanup=False)
        raise
    else:
        app.close()


if __name__ == "__main__":
    main()
