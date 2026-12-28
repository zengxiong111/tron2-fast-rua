"""OpenUSD tests need no RTX or robot mesh installation."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

Usd = pytest.importorskip("pxr.Usd")
UsdGeom = pytest.importorskip("pxr.UsdGeom")
pytest.importorskip("examples.cabinet_usd")
mj = pytest.importorskip("mujoco")


scene = pytest.importorskip("rua_harness.benches.tron2.changchun_isaac")


def test_station_names_and_scan_axis():
    cfg = scene._Rack(upper_pitch=0.24, lower_pitch=0.20)
    names = [name for name, *_ in cfg.geometry()]
    assert len(names) == len(set(names))
    assert all(name.isidentifier() for name in names)
    stage = Usd.Stage.CreateInMemory()
    UsdLux = pytest.importorskip("pxr.UsdLux")
    UsdLux.DomeLight.Define(stage, "/World/Sky")
    path = scene._studio(stage, cfg)["scanner"]
    pose = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))
    np.testing.assert_allclose(pose.ExtractTranslation(), [cfg.x, cfg.y, cfg.shelf + 0.357])


def test_pose_samples_match_actual_qpos():
    m = mj.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="red_block"><freejoint/><geom type="sphere" size="0.01"/></body></worldbody></mujoco>'
    )
    d = mj.MjData(m)
    stage = Usd.Stage.CreateInMemory()
    body = UsdGeom.Xform.Define(stage, "/World/Puck")
    rows = [dict(sim_time_s=0.04 * i, qpos=[i, 0, 0, 1, 0, 0, 0], red_block_m=[i, 0, 0]) for i in (0, 1, 2)]
    scene._animate(stage, {1: body}, m, d, rows)
    assert stage.GetEndTimeCode() == 2
    assert stage.GetTimeCodesPerSecond() == 25
    assert body.GetPrim().GetAttribute("xformOp:translate:trace").Get(1)[0] == 1
    with pytest.raises(ValueError, match="contiguous"):
        scene._animate(stage, {1: body}, m, d, rows[::2])
    rows[0]["red_block_m"] = [3, 0, 0]
    with pytest.raises(ValueError, match="inconsistent"):
        scene._animate(Usd.Stage.CreateInMemory(), {}, m, d, rows)


@pytest.mark.skipif(not os.getenv("TRON2_SCAN_TRIAL"), reason="requires real scan trial and DAM XML")
def test_measured_scene(tmp_path):
    trial = Path(os.environ["TRON2_SCAN_TRIAL"])
    manifest = scene.export(trial, Path(os.environ["DAM_XML"]), tmp_path)
    stage = Usd.Stage.Open(str(tmp_path / "scene.usdc"))
    assert not stage.GetRootLayer().GetExternalReferences()
    assert len(manifest["cameras"]) == 7
    for name in ["d405_housing_L", "d405_housing_R", "d455_housing"]:
        assert any(p.GetName() == name for p in stage.Traverse())
    rows = json.loads((trial / "trace.json").read_bytes())
    attr = stage.GetAttributeAtPath("/World/Puck.xformOp:translate:trace")
    assert attr.GetNumTimeSamples() == len(rows)
    for i in [0, len(rows) // 2, len(rows) - 1]:
        np.testing.assert_allclose(attr.Get(i), rows[i]["red_block_m"], rtol=0, atol=1e-6)
