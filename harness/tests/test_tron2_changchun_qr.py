"""Independent scanner checks. No controller or Isaac installation is needed."""

import cv2
import numpy as np
import pytest

from rua_harness.benches.tron2 import changchun_qr as qr


def test_no_read_without_matching_pixels():
    im = np.full((768, 768, 4), 255, np.uint8)
    assert not qr.decode(im)["matched"]
    for code in ("OTHER-DISC", qr.TEST_CODE):
        patch = np.kron(qr.modules(code), np.ones((7, 7), np.uint8))
        im[300 : 300 + len(patch), 300 : 300 + len(patch), :3] = patch[..., None]
        report = qr.decode(im)
        assert report["decoded"] == code
        assert report["matched"] == (code == qr.TEST_CODE)
        assert np.allclose(report["xy_mm"], [3.15, -3.15], atol=0.3)
    assert qr.decode(cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE))["matched"]


def test_visual_only_label():
    usd = pytest.importorskip("pxr.Usd")
    physics = pytest.importorskip("pxr.UsdPhysics")
    stage = usd.Stage.CreateInMemory()
    with pytest.raises(ValueError):
        qr.install(stage)
    body = stage.DefinePrim("/World/Rack/Puck", "Xform")
    assert qr.install(stage) == qr.CAMERA
    assert len(body.GetChildren()) == 2
    for surface in body.GetChildren():
        assert not surface.HasAPI(physics.CollisionAPI)
        assert not surface.HasAPI(physics.RigidBodyAPI)
