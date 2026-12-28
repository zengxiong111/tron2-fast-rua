"""Offline checks for actual latch travel, spring return and the private RTX bridge."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "tron2_door"


def load_script(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakePlant:
    """Supply measured transforms in xyz, wxyz order, as after isaac_full.pose."""

    def __init__(self, world, runtime):
        self.sim = world
        self.part = [0, 0, 0, 1, 0, 0, 0]
        self.base = [0, 0, 0]
        self.tick, self.dt = 0, 0.001
        self.hold_steps = [0, 0]
        self.command = [1, 0]
        self.normal = [0, 0, 2, 2]

    def snapshot(self):
        return {"openings": self.command, "puck": self.part}


@pytest.fixture
def physics(monkeypatch):
    stub = SimpleNamespace(Plant=FakePlant, PUCK="/World/Rack/Puck", pose=lambda x: x)
    monkeypatch.setitem(sys.modules, "isaac_full", stub)
    return load_script(SCRIPTS / "door_physics.py")


@pytest.mark.parametrize("yaw", [-100, -70, 0, 45, 90, 100])
def test_measure_in_leaf_frame(physics, yaw):
    origin = [1.6, -0.3, 1.1]
    leaf = Rotation.from_euler("z", yaw, degrees=True)
    lever = leaf * Rotation.from_euler("x", -18, degrees=True)
    qc = np.roll(leaf.as_quat(), 1)
    # Inverting either quaternion's sign must preserve the same press.
    actual = physics.measure(
        [*origin, *qc],
        [*origin, *-np.roll(lever.as_quat(), 1)],
        [*(origin + leaf.apply([0, 0.019, 0])), *qc],
    )
    assert np.allclose(actual, (yaw, 18, 0.019))
    assert [physics.cam_target(p) for p in (-1, 10.5, 26)] == pytest.approx([0, 0.011, 0.022])


@pytest.mark.parametrize("pull", [False, True])
def test_measured_stroke_and_contact_before_opening(physics, tmp_path, pull):
    usd = pytest.importorskip("pxr.Usd")
    scene = load_script(SCRIPTS / "build_scene.py")
    path = tmp_path / "room.usdc"
    scene.fixture(path, pull=pull)
    stage = usd.Stage.CreateInMemory()
    stage.DefinePrim("/World/Rack", "Xform").GetReferences().AddReference(str(path))
    physics.validate_door(stage)
    rest = [0, 0, 0, 1, 0, 0, 0]

    def view(name):
        return SimpleNamespace(count=1, get_transforms=Mock(return_value=[rest]))

    plant = physics.DoorPlant(SimpleNamespace(stage=stage, create_rigid_body_view=view), None)

    def sample(yaw, press, stroke, ticks=1):
        leaf = Rotation.from_euler("z", -yaw if pull else yaw, degrees=True)
        handle = leaf * Rotation.from_euler("x", -press, degrees=True)
        plant.part = [0, 0, 0, *np.roll(handle.as_quat(), 1)]
        q = np.roll(leaf.as_quat(), 1)
        plant.leaf.get_transforms.return_value = [[0, 0, 0, *q]]
        plant.bolt.get_transforms.return_value = [[*leaf.apply([0, stroke, 0]), *q]]
        for _ in range(ticks):
            plant.tick += 1
            plant._score_step()
        return plant.snapshot()["score"]

    # An obstructed bolt cannot unlock even under sustained full pressure.
    blocked = sample(0, 22, 0.013, 510)
    assert plant.spring_seat.Get() == pytest.approx(0.022)
    assert not blocked["unlocked_held"]
    plant.normal[-1] = 0
    assert not sample(0, 22, 0.020)["unlocked_held"]
    plant.normal[-1] = 2
    assert sample(0, 22, 0.020, 500)["unlocked_held"]
    assert sample(6, 21, 0.020)["opened_after_unlock"]
    plant.command[1], plant.normal = 1, [0] * 4
    assert not sample(8, 0, 0.017)["spring_returned"]
    assert plant.spring_seat.Get() == 0
    final = sample(12, 0, 0)
    assert final["swing"] == ("pull" if pull else "push")
    assert final["unlock_step"] < final["open_step"] < final["return_step"]


def test_extra_poses_only_sent_to_renderer(tmp_path):
    sim = pytest.importorskip("tron2_sim")
    examples = Path(sim.__file__).resolve().parents[1] / "examples"
    if not (examples / "isaac_full.py").exists():
        pytest.skip("requires a Mani-Sim checkout with the native Isaac examples")
    installer = load_script(SCRIPTS / "install_bridge.py")
    installer.install(examples, tmp_path)
    bridge = load_script(tmp_path / "native_bridge.py")
    keys = (
        "q base_pose mobile_q mobile step_id sim_time_s openings jaws_m net_jaw_contacts_n requested_openings"
        " puck leaf bolt score pad_forces_n"
    )
    row = {k: k for k in keys.split()}
    bridge.camera_specs = Mock(return_value={"head": {}})
    bridge.exchange = Mock(side_effect=[row, {"step_id": "step_id", "frames": {"head": {}}}])
    public = bridge.handle({"op": "capture", "names": ["head"]}, None, None)
    socket, render = bridge.exchange.call_args.args
    assert socket == "vision.sock"
    assert {"puck", "leaf", "bolt"} <= render.keys()
    assert {"puck", "leaf", "bolt", "score", "pad_forces_n"}.isdisjoint(public)


def test_continuous_steering_across_physx_wraps(physics):
    before = np.array([6.28, -6.28, -1.5, 0.7])
    prior = physics.continuous_steering(before, None)
    assert np.array_equal(prior, before)
    assert not np.shares_memory(prior, before)
    raw = np.array([-6.27, 6.27, -1.51, 0.71])
    angles = physics.continuous_steering(raw, prior)
    assert np.max(np.abs(angles - prior)) < 0.02
    assert np.allclose(np.exp(1j * angles), np.exp(1j * raw))
    assert np.allclose(physics.continuous_steering(before, angles), before)
