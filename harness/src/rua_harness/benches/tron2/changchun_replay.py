"""Draw synchronized external views and contact telemetry from measured poses."""

import argparse
import json
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tron2_sim.oem_dynamics import build_oem_scene

from rua_harness.benches.tron2.changchun import Station

from .camera_options import camera_selection


def render_trial(folder, dam, output, font_path):
    rows = json.loads((folder / "trace.json").read_text())
    report = json.loads((folder / "result.json").read_text())
    cfg = Station.recorded(report["scene"])
    with camera_selection("nominal"):
        a, _ = build_oem_scene(dam_xml=dam, cabinet=cfg)
    m, d = a.model, a.data
    m.vis.global_.offwidth = 960
    m.vis.global_.offheight = 720
    m.vis.quality.offsamples = 2
    r = mj.Renderer(m, height=540, width=720)

    def render(target, dist, az, el):
        c = mj.MjvCamera()
        c.lookat[:] = target
        c.distance = dist
        c.azimuth = az
        c.elevation = el
        r.update_scene(d, camera=c)
        return r.render()

    def font(n):
        return ImageFont.truetype(font_path, n)

    f = font(26)
    g = font(22)

    def frame(i):
        row = rows[i]
        d.qpos[:] = row["qpos"]
        mj.mj_forward(m, d)
        x, y, z = row["red_block_m"]
        assert np.linalg.norm(d.body("red_block").xpos - [x, y, z]) < 1e-6
        wide = render([0.04, 0.36, 0.82], 2.55, -28, -22)
        near = render([x, y, z + 0.025], 0.56, -32, -21)
        img = Image.new("RGB", (1440, 694), "#132833")
        img.paste(Image.fromarray(wide), (0, 70))
        img.paste(Image.fromarray(near), (720, 70))
        t = ImageDraw.Draw(img)
        label = "镜头下定位" if cfg.task == "scan" else "开口盒入托"
        t.text((20, 17), "长春职大    /    " + label + "      ·      TRON2  +  Fast-RUA", font=f, fill="white")
        t.text((1410, 33), "MuJoCo   /   Mani-Sim     ·     动力学轨迹回放", anchor="rm", font=g, fill="#B5D0DD")
        left, right = row["left"]["pad_forces_n"]
        for j, line in enumerate(
            [
                f"仿真时间    {row['sim_time_s']:.2f} s",
                f"假定质量    {cfg.mass:.2f} kg",
                f"双指接触    {left:.1f} / {right:.1f} N",
                f"工件升高    {(z - cfg.center[2]) * 1000:.1f} mm",
            ]
        ):
            t.text((22 + j * 354, 632), line, font=g, fill="#91e6cb")
        t.rectangle((0, 688, 1440 * (i + 1) / len(rows), 694), fill="#66dac4")
        return img

    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1440x694",
        "-r",
        "12.5",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for i in range(0, len(rows), 2):
                proc.stdin.write(frame(i).tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("video encoding failed")
    finally:
        r.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Render a full Changchun MuJoCo trial. Requires ffmpeg and a Chinese font."
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("--dam-xml", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--font", required=True)
    args = parser.parse_args()
    render_trial(args.folder, args.dam_xml, args.out, args.font)
