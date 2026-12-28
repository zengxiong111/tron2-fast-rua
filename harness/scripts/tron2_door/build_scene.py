"""Build two furnished rooms and a passive residential door with a spring latch."""

import argparse
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

# Dimensions in metres, Z up. The jamb is at x = 0.247 +/- 0.068.
GRIP = Gf.Vec3d(0.134, -0.335, 1.005)
HINGE = Gf.Vec3d(0.269, 0.489, 1.035)
SPINDLE = Gf.Vec3d(0.134, -0.402, 1.005)
BOLT = Gf.Vec3d(0.247, -0.495, 1.005)


def translated_robot(source, dest):
    stage = Usd.Stage.Open(str(source))
    robot = stage.GetDefaultPrim()
    base = robot.GetChild("base_Link").GetAttribute("xformOp:translate").Get()
    delta = Gf.Vec3d(-0.455, -0.06, base[2]) - base
    for link in robot.GetChildren():
        if link.HasAPI(UsdPhysics.RigidBodyAPI):
            pos = link.GetAttribute("xformOp:translate")
            pos.Set(pos.Get() + delta)
    stage.GetRootLayer().Export(str(dest))


COLORS = {
    "DoorPaint": (0.052, 0.24, 0.275),
    "Moulding": (0.079, 0.32, 0.354),
    "Inset": (0.045, 0.203, 0.233),
    "Ivory": (0.88, 0.833, 0.737),
    "Plaster": (0.71, 0.65, 0.55),
    "Bedroom": (0.57, 0.683, 0.65),
    "Brass": (0.94, 0.45, 0.064),
    "Bronze": (0.255, 0.11, 0.034),
    "Oak": (0.50, 0.285, 0.134),
    "Maple": (0.64, 0.39, 0.21),
    "Walnut": (0.205, 0.095, 0.048),
    "Ink": (0.034, 0.047, 0.069),
    "Sofa": (0.33, 0.415, 0.466),
    "Rust": (0.68, 0.224, 0.136),
    "Duvet": (0.79, 0.769, 0.713),
    "Sage": (0.247, 0.437, 0.36),
    "Rug": (0.38, 0.263, 0.229),
    "Jute": (0.63, 0.51, 0.34),
}


def fixture(dest, *, replay=False, tight=False, pull=False, side_sofa=False):
    # Locate the hinge just beyond the face the slab swings towards.
    hinge = Gf.Vec3d(0.225, HINGE[1], HINGE[2]) if pull else HINGE
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    UsdLux.DomeLight.Define(stage, "/World/Sky")
    mats = {}
    for name, color in COLORS.items():
        mat = UsdShade.Material.Define(stage, "/World/Looks/" + name)
        shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Surface"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.32 if name == "Brass" else 0.72)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.43 if name in ("Brass", "Bronze") else 0.0)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        mats[name] = mat

    def body(name, mass):
        link = UsdGeom.Xform.Define(stage, "/World/" + name)
        link.AddTranslateOp().Set(GRIP)
        link.AddOrientOp().Set(Gf.Quatf(1))
        if not replay:
            UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
            UsdPhysics.MassAPI.Apply(link.GetPrim()).CreateMassAttr(mass)
        return link.GetPath()

    handle = body("Puck", 0.32)
    leaf = body("Leaf", 17.60)
    bolt = body("Bolt", 0.08)
    rooms = UsdGeom.Xform.Define(stage, "/World/Rooms").GetPath()

    def box(name, xyz, size, finish, parent=rooms, solid=True, axis=None):
        path = parent.AppendChild(name)
        if axis:
            part = UsdGeom.Cylinder.Define(stage, path)
            part.CreateAxisAttr(axis)
            part.CreateRadiusAttr(size[0])
            part.CreateHeightAttr(size[1])
        else:
            part = UsdGeom.Cube.Define(stage, path)
            part.CreateSizeAttr(1)
        offset = Gf.Vec3d(0) if parent == rooms else GRIP
        part.AddTranslateOp().Set(Gf.Vec3d(*xyz) - offset)
        if not axis:
            part.AddScaleOp().Set(Gf.Vec3d(*size))
        UsdShade.MaterialBindingAPI.Apply(part.GetPrim()).Bind(mats[finish])
        if solid and not replay:
            UsdPhysics.CollisionAPI.Apply(part.GetPrim())
        return part.GetPrim()

    # The private bridge pose named "puck" tracks only the horizontal grip in physics.
    # Its contact filter excludes the door, jambs and mounting hardware.
    shaft = box("Lever", GRIP, (0.030, 0.146, 0.028), "Brass", handle)
    box("Spindle", (0.179, -0.402, 1.005), (0.09, 0.03, 0.03), "Bronze", leaf)
    box("Escutcheon", (0.220, -0.402, 1.005), (0.036, 0.016), "Bronze", leaf, axis="X")
    box("OutsideKnob", (0.296, -0.402, 1.005), (0.031, 0.066), "Bronze", leaf, axis="X")
    box("Slab", (0.247, 0, 1.035), (0.04, 0.98, 2.046), "DoorPaint", leaf)
    # The exposed tip begins at y = -0.513. Retraction along local +Y
    # clears the strike at -0.500 and leaves the tip at -0.491 at full travel.
    box("Tongue", BOLT, (0.014, 0.036, 0.020), "Brass", bolt)
    box("Faceplate", (0.247, -0.491, 1.005), (0.026, 0.002, 0.105), "Bronze", leaf, False)
    # The panel trim is decorative. The solid door slab carries the contact geometry.
    for i, (z, h) in enumerate(((0.42, 0.61), (1.045, 0.45), (1.67, 0.55))):
        for j, side in enumerate((-1, 1)):
            x = 0.247 + side * 0.021
            box(f"Panel{i}_{j}", (x, 0, z), (0.003, 0.716, h), "Inset", leaf, False)
            for k, s in enumerate((-1, 1)):
                box(f"TrimV{i}_{j}_{k}", (x, 0.358 * s, z), (0.01, 0.018, h + 0.018), "Moulding", leaf, False)
                box(f"TrimH{i}_{j}_{k}", (x, 0, z + s * h / 2), (0.01, 0.716, 0.018), "Moulding", leaf, False)

    for i, s in enumerate((-1, 1)):
        box(f"Wall{i}", (0.247, s * 1.395, 1.31), (0.115, 1.72, 2.62), "Plaster")
        if s > 0:
            box("Jamb1", (0.247, 0.52, 1.035), (0.136, 0.04, 2.07), "Ivory")
        else:
            # A real socket in the jamb. Both vertical cheeks block the bolt
            # while seated, with 2 mm running clearance on either side.
            box("Jamb0", (0.247, -0.52, 0.4955), (0.136, 0.04, 0.991), "Ivory")
            box("Jamb0Top", (0.247, -0.52, 1.5445), (0.136, 0.04, 1.051), "Ivory")
            box("StrikeNear", (0.2085, -0.52, 1.005), (0.059, 0.04, 0.028), "Bronze")
            box("StrikeFar", (0.2855, -0.52, 1.005), (0.059, 0.04, 0.028), "Bronze")
            box("StrikeBack", (0.247, -0.53, 1.005), (0.018, 0.02, 0.028), "Bronze")
        # Door stops and the hinge knuckles are visible swing-direction cues.
        box(f"Stop{i}", (0.275 if pull else 0.219, s * 0.491, 1.035), (0.012, 0.018, 2.07), "Ivory")
        for j, t in enumerate((-1, 1)):
            box(f"Frame{i}_{j}", (0.247 + 0.075 * t, 0.54 * s, 1.07), (0.016, 0.08, 2.14), "Ivory")
            box(f"Skirt{i}_{j}", (0.247 + 0.064 * t, 1.41 * s, 0.052), (0.016, 1.66, 0.104), "Ivory")
    box("Overhead", (0.247, 0, 2.35), (0.115, 1.075, 0.54), "Plaster")
    box("Lintel", (0.247, 0, 2.104), (0.166, 1.16, 0.068), "Ivory")
    for i, z in enumerate((0.25, 1.02, 1.82)):
        box(f"Pin{i}", (hinge[0], 0.496, z), (0.008, 0.09), "Bronze", solid=False, axis="Z")

    # Furniture bounds are well clear of the passage. Visual floorboards sit on the PhysX floor.
    box("Floor", (0.2, 0, -0.012), (6.6, 4.5, 0.024), "Walnut", solid=False)
    for i in range(25):
        for j in range(3):
            box(
                f"Board{i}_{j}",
                (0.2 + (j - 1) * 2.2, (i - 12) * 0.18, 0.0006),
                (2.197, 0.178, 0.001),
                ("Maple", "Oak", "Maple", "Oak", "Maple")[(i * 3 + j) % 5],
                solid=False,
            )
    for i, x in enumerate((-1.425, 1.9)):
        box(f"Back{i}", (x, 2.27, 1.31), (3.32, 0.08, 2.62), ("Plaster", "Bedroom")[i])
        box(f"Baseboard{i}", (x, 2.221, 0.066), (3.32, 0.024, 0.132), "Ivory", solid=False)
        box(f"Picture{i}", (x, 2.21, 1.66), (1.25, 0.04, 0.78), "Walnut")
        box(f"Paper{i}", (x, 2.18, 1.66), (1.19, 0.022, 0.72), "Ivory", solid=False)
        box(f"Sun{i}", (x + 0.24, 2.159, 1.76), (0.164, 0.018), "Rust", solid=False, axis="Y")
        box(f"Hill{i}", (x - 0.17, 2.15, 1.52), (0.67, 0.02, 0.22), "Sage", solid=False)
        box(f"End{i}", ((-3.1, 3.5)[i], 0, 1.31), (0.08, 4.5, 2.62), ("Plaster", "Bedroom")[i])
    box("LoungeRug", (-1.7, 1, 0.003), (2.42, 1.93, 0.004), "Rug", solid=False)

    def sofa(name, xyz, size, finish):
        if side_sofa:
            # Rotate every piece about the settee centre, with the back facing west.
            x, y, z = xyz
            xyz = (-2.61 - (y - 1.75), 1.0 + (x + 1.52), z)
            size = (size[1], size[0], size[2])
        box(name, xyz, size, finish)

    sofa("Settee", (-1.52, 1.75, 0.265), (2.1, 0.82, 0.43), "Sofa")
    sofa("CouchBack", (-1.52, 2.07, 0.65), (2.1, 0.19, 0.61), "Sofa")
    for i in range(3):
        sofa(f"Seat{i}", (-1.52 + (i - 1) * 0.62, 1.666, 0.5), (0.6, 0.589, 0.13), "Bedroom")
    for i, s in enumerate((-1, 1)):
        sofa(f"Arm{i}", (-1.52 + 0.99 * s, 1.72, 0.52), (0.14, 0.8, 0.36), "Sofa")
        sofa(f"Cushion{i}", (-1.52 + 0.655 * s, 1.888, 0.728), (0.38, 0.16, 0.39), ("Rust", "Jute")[i])

    # In the tight layout the bed corner intercepts the swinging door.
    bed_x = 1.98 if tight else 2.39
    lamp_x = 0.776 if tight else 1.175
    box("Bedframe", (bed_x, 1.31, 0.19), (1.66, 1.73, 0.34), "Walnut")
    box("Headboard", (bed_x, 2.14, 0.615), (1.73, 0.095, 1.135), "Oak")
    box("Bed", (bed_x, 1.31, 0.441), (1.6, 1.71, 0.23), "Duvet")
    box("Comforter", (bed_x, 1.055, 0.59), (1.64, 1.21, 0.145), "Sage")
    box("Blanket", (bed_x, 0.703, 0.674), (1.64, 0.33, 0.04), "Jute")
    for i, x in enumerate((bed_x - 0.383, bed_x + 0.393)):
        box(f"Pillow{i}", (x, 1.877, 0.629), (0.69, 0.39, 0.17), "Ivory")
    box("Nightstand", (lamp_x, 1.933, 0.283), (0.48, 0.48, 0.566), "Oak")
    box("Stem", (lamp_x, 1.933, 0.738), (0.022, 0.38), "Bronze", axis="Z")
    box("Lampshade", (lamp_x, 1.933, 0.964), (0.164, 0.22), "Ivory", axis="Z")
    box("BedroomRug", (2.08, -0.49, 0.003), (2.4, 1.65, 0.004), "Jute", solid=False)

    if not replay:
        mat = UsdShade.Material.Define(stage, "/World/Looks/Contact")
        friction = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        friction.CreateStaticFrictionAttr(0.8)
        friction.CreateDynamicFrictionAttr(0.65)
        friction.CreateRestitutionAttr(0.0)
        UsdShade.MaterialBindingAPI(shaft).Bind(mat, materialPurpose="physics")

        def spring(joint, link, axis, pos, limits, dof, target, stiffness, damping, max_force):
            joint.CreateBody0Rel().SetTargets([leaf])
            joint.CreateBody1Rel().SetTargets([link])
            joint.CreateAxisAttr(axis)
            joint.CreateLocalPos0Attr(Gf.Vec3f(pos - GRIP))
            joint.CreateLocalPos1Attr(Gf.Vec3f(pos - GRIP))
            joint.CreateLowerLimitAttr(limits[0])
            joint.CreateUpperLimitAttr(limits[1])
            joint.CreateCollisionEnabledAttr(False)
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), dof)
            drive.CreateTypeAttr("force")
            drive.CreateTargetPositionAttr(target)
            drive.CreateTargetVelocityAttr(0.0)
            drive.CreateStiffnessAttr(stiffness)
            drive.CreateDampingAttr(damping)
            drive.CreateMaxForceAttr(max_force)

        # Preload the return spring against the upper stop. At rest its
        # 0.252 Nm torque overcomes the grip's 0.210 Nm gravitational moment.
        spring(
            UsdPhysics.RevoluteJoint.Define(stage, "/World/LeverJoint"),
            handle,
            "X",
            SPINDLE,
            (-26.0, 0.0),
            "angular",
            12.0,
            0.021,
            0.0016,
            0.80,
        )
        # The plant updates only the linear spring seat from measured lever
        # rotation. The latch must physically leave the strike to free the door.
        spring(
            UsdPhysics.PrismaticJoint.Define(stage, "/World/BoltJoint"),
            bolt,
            "Y",
            BOLT,
            (0.0, 0.022),
            "linear",
            0.0,
            2400.0,
            28.0,
            55.0,
        )

        joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/Hinge")
        joint.CreateBody1Rel().SetTargets([leaf])
        joint.CreateAxisAttr("Z")
        joint.CreateLocalPos0Attr(Gf.Vec3f(hinge))
        joint.CreateLocalPos1Attr(Gf.Vec3f(hinge - GRIP))
        joint.CreateLowerLimitAttr(-100.0 if pull else 0.0)
        joint.CreateUpperLimitAttr(0.0 if pull else 100.0)
    stage.GetRootLayer().Export(str(dest))
    if replay:
        # Hide just the near wall in the external cutaway. Sensing keeps the entire room.
        for name in ("Wall0", "Skirt0_0", "Skirt0_1"):
            UsdGeom.Imageable(stage.GetPrimAtPath("/World/Rooms/" + name)).MakeInvisible()
        stage.GetRootLayer().Export(str(dest.with_name("cutaway.usdc")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--tight", action="store_true", help="place the bed 41 cm closer to the swing")
    parser.add_argument("--pull", action="store_true", help="swing towards the starting room")
    parser.add_argument(
        "--side-sofa", action="store_true", help="move the sofa to the west wall for extra turning space"
    )
    args = parser.parse_args()
    if args.robot.resolve() == (args.dest / "robot.usdc").resolve():
        parser.error("keep the original robot separate")
    args.dest.mkdir(parents=True, exist_ok=True)
    translated_robot(args.robot, args.dest / "robot.usdc")
    for name in ("cabinet", "render"):
        fixture(
            args.dest / f"{name}.usdc",
            replay=name == "render",
            tight=args.tight,
            pull=args.pull,
            side_sofa=args.side_sofa,
        )


if __name__ == "__main__":
    main()
