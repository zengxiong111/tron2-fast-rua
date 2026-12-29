"""Checks for the standalone Changchun stage without starting Kit."""

import os
from pathlib import Path

import pytest

from rua_harness.benches.tron2.changchun_physx import initial_q


def test_initial_q_only_tucks_both_shoulders():
    q = list(range(14))
    expected = q.copy()
    expected[0] = expected[7] = 0.52
    assert initial_q(q) == tuple(expected)
    assert q == list(range(14))
    with pytest.raises(ValueError):
        initial_q(q[:7])


@pytest.mark.skipif(not os.environ.get("CHANGCHUN_USD"), reason="set CHANGCHUN_USD to the exported changchun.usdc")
def test_standalone_stage():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(Path(os.environ["CHANGCHUN_USD"]).resolve()))
    assert not stage.GetRootLayer().GetExternalReferences()
    assert stage.GetDefaultPrim().GetPath() == "/World"
    rack = stage.GetPrimAtPath("/World/Rack/Cabinet")
    assert rack.GetChild("lens").HasAPI(UsdPhysics.CollisionAPI)
    assert rack.GetChild("jaw_1").HasAPI(UsdPhysics.CollisionAPI)
    upper = rack.GetChild("lip2")
    assert upper.GetAttribute("xformOp:translate").Get()[2] - upper.GetAttribute("xformOp:scale").Get()[
        2
    ] / 2 == pytest.approx(0.93)
    disc = stage.GetPrimAtPath("/World/Rack/Puck")
    assert disc.HasAPI(UsdPhysics.RigidBodyAPI)
    assert not UsdPhysics.RigidBodyAPI(disc).GetKinematicEnabledAttr().Get()
    assert UsdPhysics.MassAPI(disc).GetMassAttr().Get() == 1
    tiers = {"Tier0", "Tier1", "Tier2"}
    labels = {"QRInk", "QRPaper"} if stage.GetPrimAtPath("/World/Scanner") else set()
    assert {child.GetName() for child in disc.GetChildren()} == tiers | labels
    for name in tiers:
        assert disc.GetChild(name).HasAPI(UsdPhysics.CollisionAPI)
    for name in labels:
        visual = disc.GetChild(name)
        assert visual.GetTypeName() == "Mesh"
        assert not visual.HasAPI(UsdPhysics.CollisionAPI)
        assert not visual.HasAPI(UsdPhysics.RigidBodyAPI)
    assert len(list(stage.GetPrimAtPath("/World/Robot/joints").GetChildren())) == 27
    assert stage.GetPrimAtPath("/World/Robot/base_Link").HasAPI(UsdPhysics.ArticulationRootAPI)

    sensors = {prim.GetName() for prim in stage.Traverse() if prim.GetTypeName() == "Camera"}
    assert {"head", "left_wrist", "right_wrist"} <= sensors
    for side in ("L", "R"):
        shoulder = stage.GetPrimAtPath(f"/World/Robot/joints/proximal_pitch_{side}_Joint")
        degrees = shoulder.GetAttribute("state:angular:physics:position").Get()
        assert degrees == pytest.approx(29.793806)
