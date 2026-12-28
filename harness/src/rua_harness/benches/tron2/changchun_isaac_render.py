"""Render the Changchun USD with Isaac Sim 5.1 RTX. No PhysX simulation."""

import argparse
import os
import sys
from pathlib import Path


def run(app, opt):
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image
    from pxr import Sdf, Usd, UsdGeom

    # Keep time samples on the source. Override only measured transforms in
    # a separate session, with the Isaac timeline paused throughout.
    source = Usd.Stage.Open(str(opt.scene))
    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    world.GetPrim().GetReferences().AddReference(str(opt.scene))
    for _ in range(6):
        app.update()
    attrs = [
        (a, stage.GetAttributeAtPath(a.GetPath()))
        for prim in source.Traverse()
        for a in prim.GetAttributes()
        if a.GetName().endswith(":trace") and a.GetNumTimeSamples()
    ]
    cameras = {p.GetName(): str(p.GetPath()) for p in source.Traverse() if p.IsA(UsdGeom.Camera)}
    if not attrs or opt.view not in cameras:
        raise ValueError("expected animated Changchun scene and camera")
    end = int(source.GetEndTimeCode())
    first = opt.frame if opt.frame is not None else 0
    if not 0 <= first <= end:
        raise ValueError("frame outside recording")
    size = (640, 480) if opt.view in ("head", "left_wrist", "right_wrist") else (1280, 720)
    product = rep.create.render_product(cameras[opt.view], size)
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    rep.orchestrator.set_capture_on_play(False)
    for _ in range(12):
        app.update()

    def capture(frame):
        with Sdf.ChangeBlock():
            for recorded, live in attrs:
                live.Set(recorded.Get(frame))
        rep.orchestrator.step(
            rt_subframes=max(opt.subframes, 6 if frame == first else 1), pause_timeline=True, delta_time=0.0
        )
        arr = np.asarray(rgb.get_data())
        if arr.shape[:2] != size[::-1] or arr.dtype != np.uint8 or (frame == first and arr[:, :, :3].std() < 2):
            raise RuntimeError(f"empty or invalid RTX frame {frame} {arr.shape}")
        return np.ascontiguousarray(arr[:, :, :3])

    try:
        if opt.out.suffix.lower() == ".mp4":
            import imageio_ffmpeg as ff

            writer = ff.write_frames(
                str(opt.out),
                size,
                fps=opt.fps,
                codec="libx264",
                macro_block_size=1,
                quality=None,
                output_params=["-crf", "17", "-threads", "3", "-movflags", "+faststart"],
            )
            writer.send(None)
            try:
                for n, frame in enumerate(range(first, end + 1, opt.stride)):
                    writer.send(capture(frame))
                    if n % 25 == 0:
                        print("FRAME", frame, end, flush=True)
            finally:
                writer.close()
        else:
            Image.fromarray(capture(first)).save(opt.out)
    finally:
        rgb.detach([product])
        product.destroy()
    print("SAVED", opt.out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--view", default="wide")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frame", type=int)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--fps", type=float, default=25)
    p.add_argument("--subframes", type=int, default=3)
    opt = p.parse_args()
    if min(opt.fps, opt.stride, opt.subframes) <= 0:
        p.error("fps, stride and subframes must be positive")
    opt.scene = opt.scene.resolve(strict=True)
    opt.out = opt.out.resolve()
    opt.out.parent.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(opt.gpu)
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp(
        dict(
            headless=True,
            active_gpu=opt.gpu,
            physics_gpu=0,
            multi_gpu=False,
            disable_viewport_updates=True,
            limit_cpu_threads=4,
            renderer="RayTracedLighting",
            width=1280,
            height=720,
        )
    )
    try:
        run(app, opt)
    finally:
        app.close()
