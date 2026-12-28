"""Export a Changchun Mani-Sim recording as a self-contained, animated Isaac scene.

Requires usd-core and the Mani-Sim checkout (including examples) on PYTHONPATH.
The animation is kinematic. Do not use it as an independent PhysX trial.
"""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

# Older Isaac Sim installations must be able to read the binary stage.
os.environ.setdefault("PXR_USDC_FILE_FORMAT_VERSION", "0.9.0")
from examples.cabinet_usd import export as export_cabinet
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt
from tron2_sim.oem_dynamics import build_oem_scene

from .camera_options import camera_selection
from .changchun import Station


class _Rack(Station):
    def geometry(self):
        # Negative jaw indices (e.g. jaw-1) aren't valid USD identifiers.
        return [(Tf.MakeValidIdentifier(name), *spec) for name, *spec in super().geometry()]


def _camera(stage, path, focal, aperture, near):
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(aperture[0])
    cam.CreateVerticalApertureAttr(aperture[1])
    cam.CreateClippingRangeAttr(Gf.Vec2f(near, 50))
    return cam


def _optics(stage, profile, model):
    paths = {}
    for name in ("head", "left_wrist", "right_wrist"):
        info = profile["cameras"][name]
        parent = info["parent_link"]
        path = f"/World/Robot/{parent}/{name}"
        w, h = info["image_size"]
        k = np.asarray(info["camera_matrix"])
        if not np.allclose(k, [[k[0, 0], 0, (w - 1) / 2], [0, k[0, 0], (h - 1) / 2], [0, 0, 1]]) or info.get(
            "joint_compensation"
        ):
            raise ValueError("expected the nominal centered pinhole recording")
        optical = np.asarray(info["T_parent_camera_cv"]) @ np.diag([1, -1, -1, 1])
        mount = model.cam(info["name"])
        if model.body(mount.bodyid[0]).name != parent:
            raise ValueError("camera link mismatch")
        np.testing.assert_allclose(optical[:3, 3], mount.pos, atol=1e-7)
        np.testing.assert_allclose(optical[:3, :3], Rotation.from_quat(np.roll(mount.quat, -1)).as_matrix(), atol=1e-7)
        cam = _camera(stage, path, 16.0, (16 * w / k[0, 0], 16 * h / k[1, 1]), 0.02)
        cam.AddTransformOp().Set(Gf.Matrix4d(optical.T.tolist()))
        paths[name] = path
    return paths


def _studio(stage, cfg):
    stage.GetPrimAtPath("/World/Sky").GetAttribute("inputs:intensity").Set(540.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Key")
    sun.CreateIntensityAttr(1100.0)
    sun.CreateAngleAttr(12.0)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-33, -31, -10))
    floor = UsdGeom.Cube.Define(stage, "/World/Ground")
    floor.CreateSizeAttr(1.0)
    floor.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.027))
    floor.AddScaleOp().Set(Gf.Vec3f(60, 60, 0.05))
    floor.CreateDisplayColorAttr([Gf.Vec3f(0.23, 0.27, 0.32)])
    paths = {}
    for name, eye, target, focal in [
        ("wide", (-1.97, -1.83, 1.73), (0.01, 0.34, 0.79), 27),
        ("detail", (0.618, -0.27, 0.916), (0.437, 0.14, 0.784), 31),
        ("station", (0.17, 1.33, 1.10), (cfg.x, cfg.y, 0.85), 31),
    ]:
        paths[name] = f"/World/{name}"
        cam = _camera(stage, paths[name], focal, (36.0, 20.25), 0.005)
        cam.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
        )
    # Inspection view only. Its field of view is illustrative.
    paths["scanner"] = "/World/scanner"
    cam = _camera(stage, paths["scanner"], 36.0, (18.0, 10.125), 0.003)
    cam.AddTranslateOp().Set(Gf.Vec3d(cfg.x, cfg.y, cfg.shelf + 0.357))
    return paths


def _materials(stage):
    palette = {
        "Graphite": (0.038, 0.052, 0.073),
        "Porcelain": (0.74, 0.79, 0.83),
        "Blue": (0.028, 0.19, 0.43),
        "Lens": (0.009, 0.022, 0.036),
    }
    materials = {}
    for name, color in palette.items():
        path = "/World/Materials/" + name
        mat = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.25)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.17 if name == "Lens" else 0.42)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials[name] = mat
    return materials


def _finish(name):
    if "glass" in name:
        return "Lens"
    if name.startswith(
        ("wheel", "steering", "lidar", "grasper", "d4", "chassis_camera", "wrist", "head_yaw", "lift_stand")
    ):
        return "Graphite"
    if name.startswith(("elbow", "proximal_roll", "lift_platform")):
        return "Blue"
    return "Porcelain"


def _shape(stage, path, model, g):
    if g.type[0] == mj.mjtGeom.mjGEOM_CYLINDER:
        mesh = UsdGeom.Cylinder.Define(stage, path)
        mesh.CreateRadiusAttr(float(g.size[0]))
        mesh.CreateHeightAttr(float(2 * g.size[1]))
    elif g.type[0] == mj.mjtGeom.mjGEOM_MESH:
        mesh = UsdGeom.Mesh.Define(stage, path)
        src = model.mesh(g.dataid[0])
        i, j = src.vertadr[0], src.faceadr[0]
        points = model.mesh_vert[i : i + src.vertnum[0]]
        faces = model.mesh_face[j : j + src.facenum[0]]
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.array([points.min(0), points.max(0)])))
    else:
        raise ValueError(f"unexpected visual {path}")
    mesh.AddTranslateOp().Set(Gf.Vec3d(*g.pos))
    mesh.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*g.quat))
    return mesh


def _robot(stage, model):
    UsdGeom.Xform.Define(stage, "/World/Robot")
    links = {}
    materials = _materials(stage)
    for i in range(model.ngeom):
        g = model.geom(i)
        body = int(g.bodyid[0])
        link = model.body(body).name
        if not body or link == "red_block" or g.rgba[3] == 0:
            continue
        path = "/World/Robot/" + link
        if body not in links:
            links[body] = UsdGeom.Xform.Define(stage, path)
        shape = _shape(stage, path + "/" + (g.name or f"mesh_{i}"), model, g)
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(materials[_finish(g.name or link)])
    for required in ("d405_housing_L", "d405_housing_R", "d455_housing"):
        model.geom(required)
    part = stage.GetPrimAtPath("/World/Puck")
    part.RemoveAPI(UsdPhysics.RigidBodyAPI)
    part.RemoveAPI(UsdPhysics.MassAPI)
    links[model.body("red_block").id] = UsdGeom.Xform(part)
    return links


def _animate(stage, links, model, data, rows):
    times = np.array([r["sim_time_s"] for r in rows])
    if len(times) < 2 or not np.isfinite(times).all() or not np.allclose(np.diff(times), 0.04):
        raise ValueError("expected a contiguous 25 Hz recording")
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(rows) - 1)
    stage.SetTimeCodesPerSecond(25)
    stage.SetFramesPerSecond(25)
    ops = {}
    for idx, link in links.items():
        link.ClearXformOpOrder()
        ops[idx] = (link.AddTranslateOp(opSuffix="trace"), link.AddOrientOp(UsdGeom.XformOp.PrecisionDouble, "trace"))
    for frame, row in enumerate(rows):
        data.qpos[:] = row["qpos"]
        mj.mj_kinematics(model, data)
        if not np.allclose(data.body("red_block").xpos, row["red_block_m"], atol=1e-6, rtol=0):
            raise ValueError(f"inconsistent part pose at sample {frame}")
        for idx, (translate, orient) in ops.items():
            p = Gf.Vec3d(*data.xpos[idx])
            q = Gf.Quatd(*data.xquat[idx])
            if not frame:
                translate.Set(p)
                orient.Set(q)
            translate.Set(p, frame)
            orient.Set(q, frame)


def export(folder, dam, out):
    report = json.loads((folder / "result.json").read_bytes())
    profile = json.loads((folder / "camera_profile.json").read_bytes())
    trace = (folder / "trace.json").read_bytes()
    rows = json.loads(trace)
    cfg = _Rack.recorded(report["scene"])
    if cfg.task != "scan" or cfg.profile != "disc":
        raise ValueError("expected Changchun scan recording with disc")
    out.mkdir(parents=True, exist_ok=True)
    with camera_selection("nominal"):
        adapter, _ = build_oem_scene(dam_xml=dam, cabinet=cfg)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        export_cabinet(Path(tmp), cfg)
        stage = Usd.Stage.Open(str(Path(tmp) / "cabinet.usdc"))
        links = _robot(stage, adapter.model)
        cameras = _optics(stage, profile, adapter.model)
        cameras.update(_studio(stage, cfg))
        _animate(stage, links, adapter.model, adapter.data, rows)
        output = out / "scene.usdc"
        stage.GetRootLayer().Export(str(output))
    checked = Usd.Stage.Open(str(output))
    if not checked or any(not checked.GetPrimAtPath(path) for path in cameras.values()):
        raise ValueError("incomplete USD")
    manifest = dict(
        source="Mani-Sim kinematic replay",
        frames=len(rows),
        fps=25,
        start_s=rows[0]["sim_time_s"],
        links=len(links) - 1,
        cameras=cameras,
        scene=report["scene"],
        trace_sha256=hashlib.sha256(trace).hexdigest(),
    )
    (out / "scene.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--dam-xml", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(export(args.folder, args.dam_xml, args.out))
