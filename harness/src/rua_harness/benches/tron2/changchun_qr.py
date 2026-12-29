"""Optical test label for the Changchun disc. The scanner only consumes RGB pixels."""

import cv2
import numpy as np

TEST_CODE = "TEST-CC-001"
CAMERA = "/World/Scanner"
SIDE = 0.036
FOCAL = 42.0
APERTURE = 18.0
# Pinhole calibration assumes a seated, level 34 mm disc on the 730 mm table.
DISTANCE = 1.087 - 0.76408


def modules(code):
    image = cv2.QRCodeEncoder_create().encode(code)
    y, x = np.where(image == 0)
    return np.pad(image[y.min() : y.max() + 1, x.min() : x.max() + 1], 4, constant_values=255)


def install(stage, code=TEST_CODE):
    """Author two visual meshes on the rigid disc and a calibrated downward lens."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    puck = "/World/Rack/Puck"
    if not stage.GetPrimAtPath(puck):
        raise ValueError("no Changchun disc")
    cells = modules(code)
    pitch = SIDE / len(cells)
    for color, name, intensity in ((0, "Ink", 0.002), (255, "Paper", 0.92)):
        # Adjacent faces share a plane 80 microns above the metal. No extra
        # physics, mass, collision shape or external texture is attached.
        mesh = UsdGeom.Mesh.Define(stage, f"{puck}/QR{name}")
        points = []
        for row, col in np.argwhere(cells == color):
            x, y = col * pitch - SIDE / 2, SIDE / 2 - row * pitch
            points.extend(
                [(x, y, 0.01708), (x, y - pitch, 0.01708), (x + pitch, y - pitch, 0.01708), (x + pitch, y, 0.01708)]
            )
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([4] * (len(points) // 4))
        mesh.CreateFaceVertexIndicesAttr(list(range(len(points))))
        mesh.CreateSubdivisionSchemeAttr("none")
        rgb = Gf.Vec3f(intensity)
        mesh.CreateDisplayColorAttr([rgb])
        mat = UsdShade.Material.Define(stage, "/World/QR" + name)
        shader = UsdShade.Shader.Define(stage, "/World/QR" + name + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(rgb)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    cam = UsdGeom.Camera.Define(stage, CAMERA)
    cam.CreateFocalLengthAttr(FOCAL)
    cam.CreateHorizontalApertureAttr(APERTURE)
    cam.CreateVerticalApertureAttr(APERTURE)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.003, 5.0))
    cam.AddTranslateOp().Set(Gf.Vec3d(0.15, 0.78, 1.087))
    return CAMERA


def decode(rgb, expected=TEST_CODE):
    """Decode from a real exposure. Offset is an optical estimate for a seated disc."""
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] not in (3, 4) or image.dtype != np.uint8:
        raise ValueError("expected RGB or RGBA uint8")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    detector = cv2.QRCodeDetector()
    decoded, corners, _ = detector.detectAndDecode(gray)
    if not decoded:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        decoded, corners, _ = detector.detectAndDecode(binary)
    result = dict(
        decoded=decoded,
        expected=expected,
        matched=bool(decoded and decoded == expected),
        corners_px=None,
        offset_mm=None,
        xy_mm=None,
    )
    if decoded:
        p = corners.reshape(4, 2).astype(float)
        center = (np.array(gray.shape[::-1]) - 1) / 2
        delta = (p.mean(axis=0) - center) * [1, -1] * (1000 * DISTANCE * APERTURE / FOCAL / gray.shape[1])
        result.update(corners_px=p.tolist(), xy_mm=delta.tolist(), offset_mm=float(np.linalg.norm(delta)))
    return result


if __name__ == "__main__":
    import argparse
    import hashlib
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Recheck a saved square scanner image independently of PhysX.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--expected", default=TEST_CODE)
    args = parser.parse_args()
    raw = args.image.read_bytes()
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape[0] != bgr.shape[1]:
        parser.error("expected a square, uncropped scanner image")
    report = decode(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), args.expected)
    report.update(image_sha256=hashlib.sha256(raw).hexdigest())
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["matched"] else 1)
