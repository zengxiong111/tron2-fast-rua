"""Check dynamic scoring and retiming. Opt in separately to the actual controller VM."""

import json
import os

import numpy as np
import pytest

pytest.importorskip("tron2_sim.oem_runtime")
pytest.importorskip("mujoco")

from rua_harness.benches.tron2.__main__ import main
from rua_harness.benches.tron2.dynamic import DynamicBackend, _score, _trajectory
from rua_harness.benches.tron2.pickup import _placement


def sample(z=0.1, hold=0.6, forces=(4.0, 3.0), t=1.0, y=0.0):
    return _score(
        dict(
            red_block_m=[0.0, y, z],
            initial_red_block_m=[0.0, 0.0, 0.0],
            continuous_hold_s=hold,
            left=dict(pad_forces_n=forces),
            step_id=round(t * 1000),
            sim_time_s=t,
            command_seq=500,
        )
    )


def test_cannot_score_from_height_or_closed_gripper_alone():
    assert sample(z=0.06, hold=0.5)["success"]
    for failed in [sample(z=0.0599), sample(hold=0.499), sample(forces=(2.0, 0.0)), sample(forces=(0.0, 2.0))]:
        assert not failed["success"]


def test_place_requires_unbroken_transport_and_release_at_the_destination():
    held = sample()
    carried = sample(t=2.0, y=0.08, hold=1.6)
    released = sample(t=4.0, y=0.08, z=0, hold=0, forces=(0.0, 0.0))
    goal = [0, 0.08, 0]
    assert _placement(held, carried, released, goal)["success"]
    assert not _placement(held, dict(carried, continuous_hold_s=0.55), released, goal)["success"]
    assert not _placement(held, carried, held, goal)["success"]
    assert not _placement(held, carried, released, [0, 0.12, 0])["success"]
    assert not _placement(held, carried, dict(released, left_pad_forces_n=[1.0, 0.0]), goal)["success"]


def test_servoj_retiming_keeps_all_ik_knots_and_checks_fastest_axis():
    knots = np.zeros((5, 16))
    knots[1:3, 0] = 0.2
    knots[3:, 6] = 0.35
    dt = DynamicBackend._cost(None, knots, 4, False)
    assert DynamicBackend._cost(None, knots, 4, True) == 2 * dt
    path = _trajectory(knots, dt)
    np.testing.assert_array_equal(path.positions, knots[:, :14])
    durations = np.diff(path.timestamps)
    assert durations.min() >= 0.025
    assert np.abs(np.diff(path.positions, axis=0) / durations[:, None]).max() <= 0.800001


@pytest.mark.skipif(os.environ.get("TRON2_RUN_OEM_VM") != "1", reason="requires Arm guest, OEM assets and rendering")
@pytest.mark.parametrize("flags", [["--pickup"], ["--pickup", "--open-gripper"], ["--pick-place"]])
def test_rgbd_trajectory_from_prepare_with_firmware(tmp_path, flags):
    assert main([*flags, "--out", str(tmp_path)]) == 0
    (folder,) = tmp_path.iterdir()
    record = json.loads((folder / "result.json").read_text())
    control = "--open-gripper" in flags
    assert record["success"] is (not control)
    assert record["check_passed"]
    assert record["motion_backend"] == "mujoco_dynamic"
    assert len(record["motions"]) == (6 if "--pick-place" in flags else 3)
    assert all(m["reached"] and m["published_frames"] > 1 for m in record["motions"])
    assert "red_block_m" not in (folder / "states.jsonl").read_text()
    trace = json.loads((folder / "trace.json").read_text())
    assert trace[-1]["command_seq"] > trace[0]["command_seq"]
    assert all(np.max(np.abs(t["effort"])) > 0 for t in trace[-10:])
    assert (folder / "frames" / "lift_left_wrist.jpg").is_file()
    if control:
        assert abs(record["evaluation"]["lift_m"]) < 0.001
    else:
        assert any(t["continuous_hold_s"] >= 0.5 for t in trace)


def test_failed_final_feedback_cannot_score_a_previous_hold():
    from unittest.mock import Mock

    backend = DynamicBackend.__new__(DynamicBackend)
    backend._closed = False
    backend._rig = None
    backend.driver = Mock()
    backend._observe = Mock(side_effect=RuntimeError("lost feedback"))
    with pytest.raises(RuntimeError, match="lost feedback"):
        backend.close()
    backend.driver.close.assert_called_once()
    assert backend.evaluation() == {"success": False, "source": "controller_fault", "error": "lost feedback"}
