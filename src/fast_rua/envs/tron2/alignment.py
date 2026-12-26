"""Check a recorded RoboDojo pickup against TRON2-Mani-Sim and deployment frames.

Read-only. No inference, controller startup, hardware connection or commands.
"""

import argparse
import io
import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory


def reset_geometry(initial, sliders, midpoint):
    """Compare the mounted pickup fixture to the controller's SDK TCP at the same q."""
    import mujoco as mj
    import numpy as np
    from tron2_robodojo.robodojo_scissors import mount
    from tron2_sim.backends import MODEL_XML
    from tron2_sim.backends.lab_model import prepare_model
    from tron2_sim.deployment import pose_matrix, sdk_grasp_point

    xml = Path(os.environ["TRON2_RUNTIME"]) / MODEL_XML["dach"].relative_to("runtime")
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "fixture.xml"
        names, *_ = prepare_model(xml, source)
        mount(source)
        model = mj.MjModel.from_xml_path(str(source))
    data = mj.MjData(model)
    for name, value in zip(names, initial["q"], strict=True):
        data.joint(name).qpos[0] = value
    for name, value in zip(("grip_a", "grip_b"), sliders, strict=True):
        data.joint(name).qpos[0] = value
    mj.mj_fwdPosition(model, data)
    base, wrist = data.body("base_Link"), data.body("wrist_roll_L_Link")
    R = base.xmat.reshape(3, 3).T
    wrist_rotation = R @ wrist.xmat.reshape(3, 3)
    # Fast-RUA-TRON2 @67b8b5f, real/tron2/self_collision.py (_WRIST_TO_SDK_TCP_M).
    predicted = R @ (wrist.xpos - base.xpos) + wrist_rotation @ [-0.0338, 0.0, -0.2125]
    ee = initial["ee_pose"][:7]
    sdk = pose_matrix(ee)
    if not np.allclose(predicted, sdk[:3, 3], atol=1e-5, rtol=0) or not np.allclose(
        wrist_rotation, sdk[:3, :3], atol=1e-5, rtol=0
    ):
        raise ValueError("reset SDK TCP and joint FK disagree")
    center = (data.geom("grip_a").xpos + data.geom("grip_b").xpos) / 2
    if np.linalg.norm(R @ (center - base.xpos) - midpoint) >= 0.001:
        raise ValueError("recorded base pose and finger FK disagree")
    site = R @ (data.site("grip_tcp").xpos - base.xpos)
    result = dict(sdk_tcp_m=ee[:3], fixture_tcp_m=site.tolist())
    for prompt, offset in (("tron2", 30), ("v1", 42)):
        point = sdk_grasp_point(ee, offset_mm=offset)
        result[prompt] = dict(grasp_m=point.tolist(), delta_wrist_m=(wrist_rotation.T @ (point - site)).tolist())
    return result


def replay(archive, dojo=None):
    """Read the two-turn client archive and corresponding host result."""
    import numpy as np

    try:
        from tron2_sim.deployment import parallel_grip, pose_matrix
    except ModuleNotFoundError as exc:
        raise RuntimeError("Replay needs the matching tron2-mani-sim checkout with tron2_sim.deployment") from exc

    from . import guided, multiturn
    from .vision import check_location

    report = json.loads((dojo or archive / "dojo.json").read_text())
    result = json.loads((archive / "episode.json").read_text())
    turns = result["turns"]
    if multiturn.finish(report, turns, uid=result["episode"]["uid"]) != result:
        raise ValueError("episode differs from host trace")
    base = pose_matrix([*report["base_xyz"], *report["base_wxyz"]])
    initial = report["episode"]["initial"]
    location = json.loads((archive / "location.json").read_text())
    readings = []
    target = None
    for row in turns:
        data = {ext: (archive / f"turn-{row['turn']}.{ext}").read_bytes() for ext in ("png", "npz")}
        if {k: sha256(v).hexdigest() for k, v in data.items()} != row["hashes"]:
            raise ValueError("recorded image digest mismatch")
        guided.verify_frame(row, data)
        if row["turn"] == 1:
            if location["frame_sha256"] != row["hashes"]["npz"]:
                raise ValueError("stale location")
            with np.load(io.BytesIO(data["npz"]), allow_pickle=False) as frame:
                if not np.array_equal(frame["q"], initial["q"]):
                    raise ValueError("reset joints disagree")
                if location["status"] == "located":
                    camera = check_location(frame, location).in_base(base)
                    target = camera.to_world(location["pixel_xy"]).tolist()
        sample = row["sample"]
        goal = 0.0 if row["turn"] == 2 and turns[0]["action"] == "close" else None
        midpoint = base[:3, :3].T @ (sample["pad_midpoint"] - base[:3, 3])
        grip = parallel_grip(sample["sliders_m"], requested_opening=goal)
        readings.append(dict(step=row["step"], pad_midpoint_m=midpoint.tolist(), left_grip=grip))
    reset = reset_geometry(initial, turns[0]["sample"]["sliders_m"], readings[0]["pad_midpoint_m"])
    return dict(frame="base_Link", camera="external", target_m=target, reset=reset, turns=readings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("validation/tron2/turns/guarded"))
    parser.add_argument("--dojo", type=Path, help="host dojo/result.json (default: archive/dojo.json)")
    args = parser.parse_args()
    print(json.dumps(replay(args.archive, args.dojo), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
