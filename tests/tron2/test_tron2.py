"""Offline protocol and failure checks. These fixtures do not exercise Kit or certify a lift."""

import sys
import unittest
from multiprocessing import Pipe
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from fast_rua.agent_loop.episode import Episode
from fast_rua.agent_loop.protocol import InvalidAction
from fast_rua.envs.tron2.env import Tron2Env, check_action, joint_state, terminal_result
from fast_rua.envs.tron2.worker import PickupPolicy
from fast_rua.sim.schemas import ServerContext

CLOSE = {"left": {"close": 1, "lift": 1}}
OPEN = {"left": {"close": 0, "lift": 1}}
ARM = tuple(i / 100 for i in range(14))
SLIDERS = (0.001, 0.002)
STATE = joint_state(ARM, SLIDERS)


def fixture(success=True, other=0.0):
    n = 59 if success else 200
    samples = []
    for i in range(n):
        action = {"gripper": "hold", "arm": "hold"}
        if i == 4:
            action["gripper"] = "close" if success else "open"
        if i == 20:
            action["arm"] = "lift"
        samples.append(dict(step=40 * i, sliders_m=SLIDERS, action=action))
    motion = dict(
        episode_id=17,
        status="reset" if success else "reached",
        reason="episode_ended" if success else None,
        operation="servo_j",
        target_group=0,
        published_frames=42,
    )
    ep = dict(
        initial=dict(q=ARM + (0.0, 0.0), episode_id=17, command_seq=1, step_id=0),
        final=dict(episode_id=17, command_seq=101, step_id=40 * n),
        done=True,
        truncated=False,
        success=success,
        reward=float(success),
        lift_m=0.101 if success else 0.001,
        actions=n,
        physics_steps=40 * n,
    )
    return dict(
        integration="passed",
        policy="external",
        task="general_pickup",
        robot="DACH_TRON2A",
        mode="pickup",
        motion_at_end=motion,
        episode=ep,
        samples=samples,
        other_rise_m=other,
        pickup_passed=success and other <= 0.05,
    )


class Tron2Tests(unittest.TestCase):
    def test_checked_schema_includes_binary_bounds(self):
        check_action(CLOSE)
        check_action(OPEN)
        for bad in (True, "1", 0.5, 2, float("nan"), float("inf")):
            with self.assertRaises(InvalidAction):
                check_action({"left": {"close": bad, "lift": 1}})
        for bad in ({"left": {"close": 1, "lift": 0}}, {"right": {"close": 0, "lift": 1}}, {}, None):
            with self.assertRaises(InvalidAction):
                check_action(bad)

    def test_joint_order_and_bad_readings(self):
        self.assertEqual(STATE["right_rad"]["q1"], ARM[7])
        self.assertEqual(STATE["left_rad"]["q7"], ARM[6])
        self.assertEqual(STATE["left_sliders_m"]["b"], SLIDERS[1])
        for q in (ARM[:-1], ARM[:-1] + (float("nan"),)):
            with self.assertRaises(ValueError):
                joint_state(q, SLIDERS)

    def test_actual_pipe_observation_and_macro(self):
        for close in (False, True):
            client, worker = Pipe()
            with client, worker:
                policy = PickupPolicy(worker)
                client.send(close)
                commands = [policy(dict(step=step, q=ARM, sliders_m=SLIDERS)) for step in range(0, 920, 40)]
                self.assertEqual(client.recv(), (ARM, SLIDERS))
                self.assertEqual(commands[4], {"gripper": "close" if close else "open"})
                self.assertEqual(commands[20], {"arm": "lift"})
                self.assertEqual(sum(bool(item) for item in commands), 2)
                with self.assertRaises(RuntimeError):
                    policy({"step": 800})

    def test_official_reward_is_separate_from_extra_filter(self):
        for close, other, passed in ((False, 0.0, False), (True, 0.05, True), (True, 0.051, False)):
            action = CLOSE if close else OPEN
            result = terminal_result(fixture(close, other), action, STATE)
            self.assertEqual(result["pickup_passed"], passed)
            self.assertEqual(result["control_cycles"], 59 if close else 200)
            self.assertIsNone(result["images"])
            episode = Episode({})
            episode.update(result)
            self.assertEqual(episode.chunk_rewards, [float(close)])
            self.assertTrue(episode.done)
            self.assertEqual(episode.success, close)
            self.assertEqual(episode.actions, [action])
            self.assertEqual(result["executed"], 1)

    def test_cannot_attribute_success_to_another_action_or_initial_state(self):
        with self.assertRaises(RuntimeError):
            terminal_result(fixture(), OPEN, STATE)
        with self.assertRaises(RuntimeError):
            terminal_result(fixture(), CLOSE, joint_state(ARM, (0.0, 0.0)))
        for bad in (
            dict(integration="failed"),
            dict(policy="scripted"),
            dict(other_rise_m=0.11),
            dict(pickup_passed=False),
            dict(other_rise_m=float("nan")),
        ):
            with self.assertRaises(RuntimeError):
                terminal_result({**fixture(), **bad}, CLOSE, STATE)

    def test_reject_incomplete_episode_and_bad_commands(self):
        for change in (dict(done=False), dict(truncated=True), dict(actions=3), dict(reward=0.0), dict(lift_m=0.1)):
            report = fixture()
            report["episode"].update(change)
            with self.assertRaises(RuntimeError):
                terminal_result(report, CLOSE, STATE)
        for change in (dict(status="failed"), dict(reason="timeout"), dict(target_group=1), dict(published_frames=1)):
            report = fixture()
            report["motion_at_end"].update(change)
            with self.assertRaises(RuntimeError):
                terminal_result(report, CLOSE, STATE)
        report = fixture()
        report["samples"][20]["action"]["arm"] = "hold"
        with self.assertRaises(RuntimeError):
            terminal_result(report, CLOSE, STATE)

    def test_never_consume_stale_output(self):
        with TemporaryDirectory() as out:
            env = Tron2Env(out=out)
            with self.assertRaises(RuntimeError):
                env.step(CLOSE)
            with self.assertRaises(FileExistsError):
                env.open()
            env.close()
            env.close()
            with self.assertRaises(RuntimeError):
                env.open()

    def test_upstream_run_replies_on_failure_and_exits_on_eof(self):
        a, b = Pipe()
        thread = Thread(target=Tron2Env.run, args=(b,), daemon=True)
        thread.start()
        with a, TemporaryDirectory() as out:
            self.assertTrue(a.poll(3))
            self.assertEqual(a.recv(), "ready")
            a.send({"op": "open", "env_args": {"out": out}})
            self.assertTrue(a.poll(3))
            self.assertIn("FileExistsError", a.recv()["error"])
        thread.join(timeout=3)
        b.close()
        self.assertFalse(thread.is_alive())

    @unittest.skipUnless(sys.platform.startswith("linux"), "upstream SimulatorProcess uses Linux prctl")
    def test_upstream_subprocess_protocol_without_kit(self):
        import pickle

        with TemporaryDirectory() as out:
            [process], slots = Tron2Env.setup_env(ServerContext({}, Path(out), [], print))
            self.assertEqual(slots, 1)
            process.start()
            try:
                self.assertTrue(process.wait_ready(10))
                reply = pickle.loads(process.call({"op": "open", "env_args": {"out": out}}, 10))
                self.assertIn("FileExistsError", reply["error"])
            finally:
                process.close()
                process.wait_or_kill(10)
            self.assertEqual(process.poll(), 0)
