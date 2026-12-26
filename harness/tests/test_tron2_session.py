"""Host/worker API checks without vendor assets, a model or a running simulator."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from rua_harness.benches.tron2.__main__ import smoke
from rua_harness.benches.tron2.proxy import Robot
from rua_harness.benches.tron2.session import Tron2Episode, Tron2Session
from rua_harness.kernel.host import CallFailed, Stop
from rua_harness.robot.results import Grip, Homing, Mask, Move
from rua_harness.runtime.card import system_prompt
from rua_harness.runtime.episode import TOOLS, Episode, Settings


class Backend:
    step = 0
    step_limit = 100
    captures = 0
    closed = False

    def __init__(self):
        self.points = {}

    def state(self):
        reading = dict(
            tcp_m=(0.3, 0.1, 0.2),
            pitch_yaw_roll_deg=(90, 0, 0),
            joints_rad=(0,) * 7,
            width_m=0.08,
            opening=1,
            requested_opening=None,
            holding=None,
            carry_estimates=[],
            home_dist_m=0,
            home_turn_deg=0,
        )
        arms = {arm: {**reading, "tcp_m": self.points.get(arm, reading["tcp_m"])} for arm in ("left", "right")}
        return dict(**arms, head=dict(joints_rad=[0, 0]), step=self.step, step_limit=self.step_limit, table_z=-0.48)

    def frames(self):
        self.captures += 1
        pose = np.eye(4)
        pose[:3, 3] = [0.1, 0.2, 0.3]
        image = np.zeros((48, 64, 3), np.uint8)
        image[20, 10, 0] = image[20, 50, 2] = 255
        return {
            name: SimpleNamespace(
                rgb=image,
                depth_m=np.full((48, 64), 0.5),
                K=np.array([[40, 0, 30], [0, 60, 20], [0, 0, 1]]),
                T_world_camera=pose,
                capture_time_s=self.step * 0.04,
            )
            for name in ("head", "left_wrist", "right_wrist")
        }

    def goto(self, arm, xyz, **kwargs):
        if xyz is None:
            assert arm == "left" and kwargs["dry_run"] and kwargs["by"] == (0, 0, 0.01)
            xyz = (0.3, 0.1, 0.21)
        if not kwargs["dry_run"]:
            self.points[arm] = tuple(xyz)
            self.step += 1
        return Move(arm, True, not kwargs["dry_run"], xyz, (90, 0, 0), xyz, (90, 0, 0), dry_run=kwargs["dry_run"])

    def home(self, arm):
        assert arm == "both" and set(self.points) == {"left", "right"}
        self.points.clear()
        self.step += 1
        return Homing({side: (0.0, 0.0) for side in ("left", "right")})

    def gripper(self, arm, opening, *, speed, force):
        self.settings = speed, force
        self.step += 12
        goal = float(opening == "open")
        return Grip(arm, goal, goal * 0.08, False if goal else None, 12, goal, self.step_limit - self.step)

    def close(self):
        self.closed = True


@pytest.fixture
def live():
    session = Tron2Session(Backend(), "Observe")
    pictures = []
    session.open(
        Settings(), SimpleNamespace(state=lambda row: None, event=lambda row: None), lambda *args: pictures.append(args)
    )
    yield session, Robot(session.dispatch), pictures
    session.close()


def test_offline_smoke(tmp_path):
    sim = Backend()
    result = json.loads((smoke(Tron2Session(sim, "Observe"), tmp_path) / "result.json").read_text())
    assert sim.closed and result["smoke_passed"] and result["step"] == 27
    assert set(result["approaches"]) == {"left", "right"}
    assert result["success"] is None and result["evaluation"]["source"] == "none"


def test_chapter_feedback_and_budget(live):
    session, robot, _ = live
    state = robot.state()
    assert state.left.at == robot.task.start["left"][0]
    assert state["right"]["width_m"] == state.right.width_m
    assert state.head == state["head"] and state.table_z == -0.48
    assert "holding=None" in str(state) and "empty" not in repr(state.left)
    grip = robot.gripper("left", "close", speed=44, force=70)
    assert session.backend.settings == (44, 70)
    assert "grasp unverified" in str(grip) and grip.steps_left == 88
    with pytest.raises(CallFailed, match="unavailable"):
        session.dispatch("close", (), {})
    session.backend.step = session.step_limit
    with pytest.raises(Stop):
        robot.state()


def test_rgbd_optical_axes_and_capture_timing(live):
    session, robot, pictures = live
    spot = robot.to_world("head", (34, 26))
    np.testing.assert_allclose(spot.xyz, [0.15, 0.25, 0.8])
    assert robot.to_pixel(spot.xyz, "head") == (34, 26)
    assert robot.camera("left_wrist").fy_px == 60
    robot.look("all", grid=True)
    assert len(pictures) == 3 and session.backend.captures == 1
    with pytest.raises(CallFailed, match="SAM3"):
        robot.find("head", "block")
    mask = Mask(
        1,
        "head",
        "block",
        1.0,
        np.zeros((48, 64), bool),
        (0, 0, 4, 4),
        (2, 2),
        16,
        frame_id=session.host.views()["head"].frame_id,
    )
    robot.gripper("right", "open")
    robot.image("right_wrist")
    assert session.backend.captures == 2
    with pytest.raises(CallFailed, match="Stale mask"):
        robot.look("head", masks=mask)
    with pytest.raises(CallFailed, match="Stale mask"):
        robot.measure((mask,))


def test_finish_is_a_report_and_keeps_global_tools_unchanged(live):
    session, _, _ = live
    assert "done" in session.tools()[1]["function"]["parameters"]["properties"]["status"]["enum"]
    assert "done" not in TOOLS[1]["function"]["parameters"]["properties"]["status"]["enum"]
    assert session.report({"status": "done"})["success"] is None


def test_missing_isolation_prevents_cells(monkeypatch, live, tmp_path):
    session, _, _ = live
    episode = Tron2Episode(session, Settings(), tmp_path)
    monkeypatch.setattr(Episode, "_setup", lambda self: None)
    episode.kernel = SimpleNamespace(sandbox_note="seccomp unavailable")
    with pytest.raises(RuntimeError, match="sandbox"):
        episode._setup()


def test_wire_keeps_state_and_grip_wrappers_on_worker_side(live):
    from multiprocessing import Pipe

    from rua_harness.kernel import wire

    session, _, _ = live
    host, worker = Pipe()

    def rpc(name, args, kwargs):
        wire.send(worker, ("call", 1, name, args, kwargs))
        _, _, method, positional, named = wire.recv_untrusted(host)
        reply = session.dispatch(method, positional, named)
        wire.send(host, ("result", 1, reply))
        return wire.recv_trusted(worker)[2]

    with host, worker:
        robot = Robot(rpc)
        assert robot.state().left.width_m == 0.08
        assert robot.goto("left", by=(0, 0, 0.01), dry_run=True).reached
        assert "grasp unverified" in str(robot.gripper("left", "close"))
        assert "open requested" in repr(robot.gripper("left", "open"))


def test_preview_retains_kinematic_prompt_and_no_score(live):
    session, robot, _ = live
    assert session.prompt_variant() is None and robot.task.task_name == "tron2_sim"
    assert "kinematics only" in system_prompt(session.prompt_folder(), session.prompt_variant())
    assert "Both colored blocks are fixed" in session.card(Settings())[0]
    assert session.report(None)["evaluation"] == {"source": "none"}


@pytest.mark.parametrize("success", [True, False])
def test_dynamic_pickup_keeps_score_private_until_report(success):
    class DynamicBackend(Backend):
        dynamic = True
        evaluations = 0

        def state(self):
            state = super().state()
            state["left"]["contacts"] = 2
            return state

        def evaluation(self):
            self.evaluations += 1
            return {"source": "test", "success": success, "private_metric": 123}

    backend = DynamicBackend()
    session = Tron2Session(backend, "Lift the red cube.")
    settings = Settings()
    session.open(settings, SimpleNamespace(state=lambda row: None, event=lambda row: None), lambda *args: None)
    try:
        robot = Robot(session.dispatch)
        assert session.prompt_variant() == "dynamic" and robot.task.task_name == "tron2_pickup"
        assert "lift and hold" in system_prompt(session.prompt_folder(), session.prompt_variant())
        card, metadata = session.card(settings)
        assert "60 mm" in card and "0.5 s" in card and "fixed" in card
        assert "Both colored blocks are fixed" not in card
        assert robot.state().left["contacts"] == 2 and robot.state().left.holding is None
        assert "private_metric" not in repr((card, metadata, robot.task, robot.state().left.feedback))
        with pytest.raises(CallFailed, match="unavailable"):
            session.dispatch("evaluation", (), {})
        assert not session.over and session.conclude(1.0) == {"step": 0, "step_limit": 100}
    finally:
        session.close()

    # Episode closes the session before asking for its report. A model claiming
    # completion must have no influence on the final contact and height checks.
    assert backend.evaluations == 0
    finish = {"status": "done", "summary": "Finished."}
    report = session.report(finish)
    assert backend.evaluations == 1
    assert report["success"] is success and report["evaluation"]["private_metric"] == 123
    assert report["agent_report"] == finish and report["prompt_variant"] == "dynamic"
