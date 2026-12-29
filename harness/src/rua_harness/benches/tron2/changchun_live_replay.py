"""Build a paused RTX inspection replay from actual Isaac tensor poses (25 Hz)."""

import argparse
import json
import os
from pathlib import Path

import numpy as np


def export(folder, out):
    os.environ.setdefault("PXR_USDC_FILE_FORMAT_VERSION", "0.9.0")
    from pxr import Gf, Usd, UsdGeom, UsdLux

    stage = Usd.Stage.Open(str(folder / "live.usdc"))
    rows = [json.loads(s) for s in (folder / "trace.jsonl").read_text().splitlines()]
    if len(rows) < 2 or not np.all(np.diff([r["step_id"] for r in rows]) == 40):
        raise ValueError("missing or non-contiguous PhysX samples")
    stage.SetTimeCodesPerSecond(25)
    stage.SetFramesPerSecond(25)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(rows) - 1)
    ops = {}
    for link in [*rows[0]["body_poses"], "Puck"]:
        path = "/World/Rack/Puck" if link == "Puck" else "/World/Robot/" + link
        prim = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        prim.ClearXformOpOrder()
        ops[link] = (prim.AddTranslateOp(opSuffix="trace"), prim.AddOrientOp(UsdGeom.XformOp.PrecisionDouble, "trace"))
    for i, row in enumerate(rows):
        for link, (t, q) in ops.items():
            if link == "Puck":
                x, y, z, w, a, b, c = row["puck"]
            else:
                x, y, z, a, b, c, w = row["body_poses"][link]
            t.Set(Gf.Vec3d(x, y, z), i)
            q.Set(Gf.Quatd(w, a, b, c), i)
    for name, eye, target, focal in [
        ("wide", (-1.97, -1.83, 1.73), (0.01, 0.34, 0.79), 26),
        ("detail", (0.618, -0.27, 0.916), (0.437, 0.14, 0.784), 31),
        ("station", (0.17, 1.33, 1.10), (0.15, 0.78, 0.85), 31),
    ]:
        camera = UsdGeom.Camera.Define(stage, "/World/" + name)
        camera.CreateFocalLengthAttr(focal)
        camera.CreateHorizontalApertureAttr(36)
        camera.CreateVerticalApertureAttr(20.25)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.005, 50))
        camera.AddTransformOp(opSuffix="film").Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
        )
    sun = UsdLux.DistantLight.Define(stage, "/World/Key")
    sun.CreateIntensityAttr(1050.0)
    sun.CreateAngleAttr(14.0)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-33, -31, -10))
    stage.GetPrimAtPath("/World/Rack/Sky").GetAttribute("inputs:intensity").Set(570.0)
    if not stage.GetRootLayer().Export(str(out)):
        raise OSError(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    export(args.folder, args.out)
