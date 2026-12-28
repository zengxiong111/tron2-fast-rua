"""Motor-only control. Keep the handle level and try to push against the seated latch."""

import argparse
import os
from pathlib import Path

from tron2_sim.deployment import pose_matrix

from rua_harness.benches.tron2.native_door import aperture, loaded, locate, summary
from rua_harness.benches.tron2.native_io import Bridge
from rua_harness.benches.tron2.native_motion import NativeMotion
from rua_harness.benches.tron2.native_single_task import dump


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host")
    parser.add_argument("--folder", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dam-xml", default=os.getenv("DAM_XML"))
    args = parser.parse_args()
    if not args.dam_xml:
        parser.error("supply --dam-xml or DAM_XML")
    root = args.out
    motion = NativeMotion(args.dam_xml)
    root.mkdir(parents=True, exist_ok=False)
    bridge = Bridge(args.host, args.folder)

    def read(i):
        r, f = bridge.capture(root / "frames", i)
        motion.update(r, frames=f)
        print(i, summary(r), motion.pad_center("right"), motion.angles("right"))
        return r, f

    def move(p):
        return bridge.call("move", q=p.positions.tolist(), times=p.timestamps.tolist())

    try:
        r, f = read(0)
        t = locate(f)
        print(t)
        for i, c in enumerate((0.075, 0)):
            T = pose_matrix(r["base_pose"])
            motion.update(dict(r, obstacle_points_base=motion.obstacles(f["head"])))
            move(motion.plan_pad("right", (t["center"] - T[:3, 3]) @ T[:3, :3] - [c, 0, 0], [0, 0, -90]))
            r, f = read(i + 1)
        bridge.call("gripper", arm="right", opening=0.0, force=80, speed=35)
        r, f = read(3)
        if not loaded(r):
            raise ValueError("grasp failed")
        before = aperture(f["head"], t)
        press = motion.pad_center("right") + [0.012, 0, 0]
        move(motion.plan_pad("right", press, motion.angles("right")))
        r, f = read(4)
        after = aperture(f["head"], t)
        print(before, after)
        dump(root / "end.json", dict(before=before, after=after, step_id=r["step_id"], loaded=loaded(r)))
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
