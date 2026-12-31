"""Live Isaac PhysX + Arm guest with synchronized, isolated RTX exposure.

Start this script from the same scene folder twice. The first instance uses
TRON2_CAMERA_WORKER=1 to render a frozen copy of each requested PhysX tick.
Leave that variable unset in the second instance, which owns all dynamics.
Use a different TRON2_ISAAC_GPU for each process when available.

Run in the directory prepared for changchun_physx.py, with changchun_qr.py
and its label assets. RPC transport is Mani-Sim's private isaac.sock.
"""

import base64
import json
import os
import uuid
from contextlib import suppress
from pathlib import Path


def run():
    import changchun_physx as scene
    import changchun_qr as qr
    import cv2
    import numpy as np
    import omni.replicator.core as rep
    from isaac_full import PREPARE, Plant, ResetSpec, VMPool
    from isaacsim.core.api import World
    from pxr import Gf, UsdGeom

    start = json.loads(Path("start.json").read_text())
    q = scene.initial_q(PREPARE)
    np.testing.assert_allclose(start["arms"], q)
    world = World(stage_units_in_meters=1.0, physics_dt=0.001, rendering_dt=0.02, device="cpu", backend="numpy")
    world.get_physics_context().set_solver_type("PGS")
    scene.build(world, start)
    world.stage.RemovePrim("/World/Floor")
    world.scene.add_default_ground_plane(static_friction=1.0, dynamic_friction=1.0, restitution=0.0)
    stage = world.stage
    paths = {k: "/World/Robot/" + v["parent"] + "/" + k for k, v in start["cameras"].items()}
    paths["scanner"] = qr.install(stage)
    UsdGeom.Camera.Get(stage, paths["head"]).GetClippingRangeAttr().Set(Gf.Vec2f(0.06, 10))
    if not os.getenv("TRON2_CAMERA_WORKER"):
        if not stage.Flatten(addSourceFileComment=False).Export("live.usdc"):
            raise OSError("could not save live.usdc")
        world.reset()

        class LivePlant(Plant):
            def snapshot(self):
                state = super().snapshot()
                state["body_poses"] = dict(
                    zip(
                        self.robot.shared_metatype.link_names, self.robot.get_link_transforms()[0].tolist(), strict=True
                    )
                )
                return state

        runtime = Path(os.environ["TRON2_RUNTIME"]).resolve()
        plant = LivePlant(world, runtime)
        np.testing.assert_allclose(plant.q[plant.indices], q, atol=1e-4)
        with (
            VMPool(runtime=runtime) as pool,
            pool.attach(plant) as session,
            Path("trace.jsonl").open("w", buffering=1) as trace,
        ):
            plant.trace = trace
            plant.session = session
            session.begin_episode(initial=ResetSpec(arm_q=q, head_q=plant.fixed_head))
            plant.advance(500)
            serve_live(plant)
        return
    # Only the rendering copy receives measured transforms. No drive or
    # physics step is issued in this process.
    products = {}
    sensors = {}
    for name, path in paths.items():
        dims = (768, 768) if name == "scanner" else tuple(start["cameras"][name]["image_size"])
        product = rep.create.render_product(path, dims)
        products[name] = product
        sensors[name] = {}
        for channel in ["rgb"] if name == "scanner" else ["rgb", "distance_to_image_plane"]:
            a = rep.AnnotatorRegistry.get_annotator(channel)
            a.attach([product])
            sensors[name][channel] = a
    rep.orchestrator.set_capture_on_play(False)
    for _ in range(12):
        app.update()
    frames = Path("frames")
    frames.mkdir(exist_ok=True)

    def encode(path, data):
        ok, buf = cv2.imencode(path.suffix, data)
        if not ok:
            raise ValueError("image encoding failed")
        path.write_bytes(buf)
        return base64.b64encode(buf).decode("ascii")

    def expose(req):
        from pxr import Sdf

        row = req["state"]
        names = req["names"]
        with Sdf.ChangeBlock():
            for key, v in row["body_poses"].items():
                body = stage.GetPrimAtPath("/World/Robot/" + key)
                body.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*v[:3]))
                body.GetAttribute("xformOp:orient").Set(Gf.Quatf(v[6], *v[3:6]))
            puck = stage.GetPrimAtPath("/World/Rack/Puck")
            v = row["puck"]
            puck.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*v[:3]))
            puck.GetAttribute("xformOp:orient").Set(Gf.Quatf(*v[3:]))
        rep.orchestrator.step(rt_subframes=4, pause_timeline=True, delta_time=0.0)
        out = {}
        for name in names:
            sensor = sensors[name]
            raw = np.asarray(sensor["rgb"].get_data())
            if raw.ndim != 3 or raw.dtype != np.uint8:
                raise ValueError(f"invalid {name} RGB {raw.shape}")
            rgb = np.ascontiguousarray(raw[:, :, :3])
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            stem = frames / f"{row['step_id']:08d}-{name}"
            if name == "scanner":
                row["scanner_png"] = encode(stem.with_suffix(".png"), bgr)
                row["qr"] = qr.decode(rgb)
                stem.with_suffix(".json").write_text(json.dumps(row["qr"]))
                return row
            info = start["cameras"][name]
            w, h = info["image_size"]
            depth = np.asarray(sensor["distance_to_image_plane"].get_data()).reshape(h, w)
            valid = np.isfinite(depth) & (depth > 0) & (depth <= 65.535)
            mm = np.zeros((h, w), dtype=np.uint16)
            mm[valid] = np.rint(depth[valid] * 1000).astype(np.uint16)
            transform = np.array(
                UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(paths[name]))
            ).T @ np.diag([1, -1, -1, 1])
            meta = dict(K=info["camera_matrix"], T=transform.tolist(), w=w, h=h)
            stem.with_suffix(".json").write_text(json.dumps(meta))
            out[name] = dict(
                **meta, rgb=encode(stem.with_suffix(".jpg"), bgr), depth=encode(stem.with_suffix(".png"), mm)
            )
        return dict(row, frames=out)

    try:
        serve_cameras(expose)
    finally:
        for key, product in products.items():
            for annotator in sensors[key].values():
                annotator.detach([product.path])
            product.destroy()


def serve_cameras(expose):
    import socket

    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind("vision.sock")
        Path("vision.sock").chmod(0o600)
        sock.listen()
        print("VISION_READY", flush=True)
        while True:
            client, _ = sock.accept()
            with client:
                req = json.loads(client.makefile("rb").readline(4000000))
                if req.get("op") == "stop":
                    Path("vision.sock").unlink(missing_ok=True)
                    break
                try:
                    result = expose(req)
                except Exception as exc:
                    import traceback

                    traceback.print_exc()
                    result = {"error": str(exc)}
                try:
                    client.sendall(json.dumps(result, allow_nan=False).encode() + b"\n")
                except (BrokenPipeError, ConnectionResetError):
                    continue


def _send(client, line):
    # A vanished SSH relay must not tear down the Arm guest after a motion.
    with suppress(OSError):
        client.sendall(line)


def serve_live(plant):
    import socket
    from concurrent.futures import ThreadPoolExecutor
    from time import monotonic

    def relay(row, names, client):
        with client, socket.socket(socket.AF_UNIX) as vision:
            try:
                vision.settimeout(60)
                vision.connect("vision.sock")
                vision.sendall(json.dumps(dict(state=row, names=names)).encode() + b"\n")
                line = vision.makefile("rb").readline(16000000)
                if not line.endswith(b"\n"):
                    raise OSError("incomplete camera response")
            except OSError as exc:
                line = json.dumps({"error": str(exc)}).encode() + b"\n"
            _send(client, line)

    epoch = uuid.uuid4().hex
    seen = set()
    last = None
    path = Path("isaac.sock")
    with socket.socket(socket.AF_UNIX) as server, ThreadPoolExecutor(1) as worker:
        server.bind(str(path))
        path.chmod(0o600)
        server.listen(2)
        # Keep exchanging motor feedback during inference. The Arm guest
        # terminates the session if the stream stalls for one second.
        server.settimeout(0.035)
        print("READY", plant.tick, flush=True)
        deadline = monotonic() + float(os.getenv("TRON2_IDLE_S", "720"))
        try:
            while monotonic() < deadline:
                plant.advance(1)
                try:
                    client, _ = server.accept()
                except TimeoutError:
                    continue
                try:
                    client.settimeout(0.2)
                    req = json.loads(client.makefile("rb").readline(4000000))
                except (OSError, ValueError):
                    client.close()
                    continue
                client.settimeout(60)
                # One in-flight call per controller. Cache its original result
                # before sending. Never execute a stale duplicate or a command
                # addressed to a previous PhysX instance.
                target = req.pop("_epoch", None)
                token = req.pop("_token", None)
                if target is not None and target != epoch:
                    with client:
                        _send(client, b'{"error":"Isaac scene changed"}\n')
                    continue
                if token is not None and token in seen:
                    with client:
                        if last and last[:2] == (token, req):
                            print("RECEIPT", token, plant.tick, flush=True)
                            _send(client, last[2])
                        else:
                            _send(client, b'{"error":"Stale or mismatched Isaac command"}\n')
                    continue
                with Path("commands.jsonl").open("a") as f:
                    print(json.dumps(dict(step_id=plant.tick, **req)), file=f)
                op = req["op"]
                if op in ("capture", "scan"):
                    worker.submit(relay, plant.snapshot(), req["names"] if op == "capture" else ["scanner"], client)
                else:
                    with client:
                        if op == "stop":
                            client.sendall(b'{"stopped":true}\n')
                            break
                        try:
                            reply = plant.execute(**req)
                        except ValueError as exc:
                            reply = {"error": str(exc)}
                        if op == "state":
                            reply = dict(reply, _epoch=epoch)
                        line = json.dumps(reply, allow_nan=False).encode() + b"\n"
                        if op != "state":
                            last = (token, req, line)
                            if token is not None:
                                seen.add(token)
                        _send(client, line)
                print("COMMAND", op, plant.tick, flush=True)
                deadline = monotonic() + float(os.getenv("TRON2_IDLE_S", "720"))
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    gpu = int(os.environ.get("TRON2_ISAAC_GPU", "4"))
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    from isaacsim import SimulationApp

    app = SimulationApp(
        dict(
            headless=True,
            active_gpu=gpu,
            physics_gpu=0,
            multi_gpu=False,
            disable_viewport_updates=True,
            limit_cpu_threads=4,
            renderer="RayTracedLighting",
        )
    )
    try:
        run()
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()
