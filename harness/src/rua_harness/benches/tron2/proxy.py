"""Robot object imported by the isolated Python worker. No simulation imports here."""

from ...robot.proxy import Robot as BimanualRobot
from ...robot.results import ArmStatus, Grip, Status


class _Arm(ArmStatus):
    def __init__(self, side, reading):
        self.feedback = reading
        self.width_m = reading["width_m"]
        self.carry_estimates = reading["carry_estimates"]
        goal = reading["requested_opening"]
        super().__init__(
            side,
            tuple(reading["tcp_m"]),
            tuple(reading["pitch_yaw_roll_deg"]),
            reading["opening"],
            reading["opening"] if goal is None else goal,
            reading["holding"],
            tuple(reading["joints_rad"]),
            reading["home_dist_m"],
            reading["home_turn_deg"],
        )

    def __getitem__(self, key):
        return self.feedback[key]

    def __repr__(self):
        return (
            f"{self.arm}: grasp point {self.at} angles {self.angles} opening {self.gripper:.2f} "
            f"holding={self.holding}  {100 * self.home_dist_m:.1f} cm / {self.home_turn_deg:.1f}° from start"
        )

    __str__ = __repr__


class _State(Status):
    def __init__(self, data):
        super().__init__(data["step"], data["step_limit"], {s: _Arm(s, data[s]) for s in ("left", "right")})
        self.head = data["head"]
        self.table_z = data["table_z"]
        self.mobile = data.get("mobile")

    def __getitem__(self, arm):
        return self.head if arm == "head" else self.arms[arm]

    def __repr__(self):
        return f"{super().__repr__()}\nTable z={self.table_z}"

    __str__ = __repr__


class _Grip(Grip):
    def __repr__(self):
        status = "grasp unverified" if self.holding is None else "open requested"
        remaining = "" if self.steps_left is None else f" [{self.steps_left} steps left]"
        return f"Grip {self.arm}: opening {self.opening:.2f} ({status})  {self.steps} steps{remaining}" + "".join(
            f"\n  note: {note}" for note in self.notes
        )

    __str__ = __repr__


class Robot(BimanualRobot):
    def state(self):
        """Read the two grasp points in base_Link, openings, joints, head and table_z."""
        return _State(super().state())

    def gripper(self, arm, opening, *, speed=50, force=50):
        """Set opening 0..1 or 'open'/'close'. Speed and force (0..100) limit the simulated drive in dynamics only."""
        result = self._call("gripper", (arm, opening), {"speed": speed, "force": force})
        return _Grip(**vars(result))

    def goto(
        self,
        arm,
        xyz=None,
        *,
        by=None,
        pitch=None,
        yaw=None,
        roll=None,
        grip=None,
        path="auto",
        dry_run=False,
        contact=False,
        gentle=False,
    ):
        """Move a grasp point in base_Link metres. Downward yaw 0 closes along Y. contact=True is unavailable."""
        return super().goto(
            arm,
            xyz,
            by=by,
            pitch=pitch,
            yaw=yaw,
            roll=roll,
            grip=grip,
            path=path,
            dry_run=dry_run,
            contact=contact,
            gentle=gentle,
        )

    def to_world(self, cam, xy, *, z=None, pair=None):
        """Use rendered depth, a plane z=, or a corresponding pixel pair in base_Link."""
        return super().to_world(cam, xy, z=z, pair=pair)

    def home(self, arm="both"):
        """Return selected arm(s) to Prepare."""
        return super().home(arm)


class MobileRobot(Robot):
    """Simulation-only DAM controls outside the deployment interface."""

    def drive(self, vx, vy, wz, lift, n):
        """DAM chassis m/s, rad/s, slide m (positive down), 40 ms intervals then brake."""
        return self._call("drive", (vx, vy, wz, lift, n), {})
