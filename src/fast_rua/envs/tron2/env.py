"""Fast-RUA environment for one pre-aligned scissors pickup in RoboDojo layout 0.

In the original no-camera mode the Kit worker expects a prompt response.
Vision mode keeps stepping during inference, until a command or the deadline.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from multiprocessing import Pipe
from pathlib import Path
from uuid import uuid4

from fast_rua.agent_loop.protocol import InvalidAction, JsonBlockProtocol
from fast_rua.sim.env import StatefulEnv
from fast_rua.sim.schemas import EnvResult, ServerContext

from .preflight import check_pickup

INSTRUCTION = "Pick up the mint-green scissors by more than 10 cm."
SCHEMA = {"left": ("close", "lift")}


def check_action(action: dict) -> None:
    JsonBlockProtocol.check_action(action, SCHEMA)
    if action["left"]["close"] not in (0, 1) or action["left"]["lift"] != 1:
        raise InvalidAction("expected close=0 or 1 and lift=1")


def joint_state(q, sliders):
    if len(q) != 14 or len(sliders) != 2 or not all(math.isfinite(x) for x in (*q, *sliders)):
        raise ValueError("expected 14 arm angles and two slider displacements")
    return {
        "left_rad": {f"q{i + 1}": float(x) for i, x in enumerate(q[:7])},
        "right_rad": {f"q{i + 1}": float(x) for i, x in enumerate(q[7:])},
        "left_sliders_m": {"a": float(sliders[0]), "b": float(sliders[1])},
    }


def terminal_result(report: dict, action: dict, initial_state: dict, *, offset=0) -> EnvResult:
    """A clean process exit alone cannot establish either integration or pickup success."""
    from .worker import command

    check_action(action)
    if (
        report["policy"] != "external"
        or report["integration"] != "passed"
        or report["mode"] != "pickup"
        or report["task"] != "general_pickup"
        or report["robot"] != "DACH_TRON2A"
    ):
        raise RuntimeError("unexpected or failed RoboDojo integration")
    ep = report["episode"]
    steps, n = ep["physics_steps"], ep["actions"]
    first, last, motion = ep["initial"], ep["final"], report["motion_at_end"]
    if (
        ep["done"] is not True
        or ep["truncated"] is not False
        or steps != n * 40
        or not 800 < steps <= 8000
        or len(report["samples"]) != n
        or first["step_id"] != 0
        or last["step_id"] != steps
        or not first["episode_id"] == last["episode_id"] == motion["episode_id"]
        or last["command_seq"] <= first["command_seq"]
        or joint_state(first["q"][:14], report["samples"][0]["sliders_m"]) != initial_state
    ):
        raise RuntimeError("incomplete or mismatched episode")
    stopped = motion["status"] == "reset" and motion["reason"] == "episode_ended"
    if (
        motion["operation"] != "servo_j"
        or motion["target_group"] != 0
        or motion["published_frames"] < 2
        or (not stopped and motion["status"] != "reached")
    ):
        raise RuntimeError("missing or failed left-arm lift")
    if type(offset) is not int or offset % 40 or not 0 <= offset <= 4800 or steps <= offset + 800:
        raise RuntimeError("invalid decision step")
    close = bool(action["left"]["close"])
    for i, frame in enumerate(report["samples"]):
        expected = {"gripper": "hold", "arm": "hold", **command(i * 40 - offset, close)}
        if frame["step"] != i * 40 or frame["action"] != expected:
            raise RuntimeError("unexpected commands in RoboDojo trace")
    # Earlier archived trials predate lift preflight. If a check is recorded,
    # it must cover the same command and finger snapshot as the host trace.
    if "lift_preflight" in report:
        guard = report["lift_preflight"]
        if (
            guard["status"] != "passed"
            or guard["step"] != offset + 800
            or guard["sliders_m"] != report["samples"][(offset + 800) // 40]["sliders_m"]
            or motion["diagnostics"]["unchecked"]
        ):
            raise RuntimeError("inconsistent lift preflight")
    reward, lift, other = ep["reward"], ep["lift_m"], report["other_rise_m"]
    if (
        reward not in (0.0, 1.0)
        or ep["success"] is not bool(reward)
        or not math.isfinite(lift)
        or not math.isfinite(other)
        or (reward and lift <= 0.1)
        or report["pickup_passed"] is not (bool(reward) and other <= 0.05)
    ):
        raise RuntimeError("inconsistent pickup scores")
    return dict(
        images=None,
        state=None,
        actions=[action],
        rewards=[float(reward)],
        executed=1,
        done=True,
        instruction=INSTRUCTION,
        outcome="done",
        env_end_reason="success" if reward else "task_failure",
        pickup_passed=report["pickup_passed"],
        physics_steps=steps,
        control_cycles=n,
        episode_id=first["episode_id"],
        lift_m=lift,
        other_rise_m=other,
        motion_status=motion["status"],
    )


class Tron2Env(StatefulEnv):
    """One native action consists of setting the left gripper and executing the fixed lift."""

    SCHEMA = SCHEMA
    CAMERAS = ()
    ENVIRONMENT_PROMPT = (
        "The left fingertips start aligned with the scissors. One macro is available. "
        "Set left.close to 1 to close or 0 to keep the gripper open. Set left.lift to 1."
    )
    LOG_KEYS = ("env_end_reason", "pickup_passed", "physics_steps", "control_cycles")
    START_TIMEOUT_S = 30.0
    OPEN_TIMEOUT_S = 180.0
    STEP_TIMEOUT_S = 300.0
    SERVER_RESOURCES = {"num_cpus": 1, "num_gpus": 1}

    @classmethod
    def task_name(cls, env_args):
        return "general_pickup"

    @classmethod
    def session_cap(cls, config):
        return 1

    @classmethod
    def setup_env(cls, context: ServerContext):
        from fast_rua.sim.process import SimulatorProcess

        if len(context.gpu_ids) > 1 or int(context.config.get("server_n", 1)) != 1:
            raise ValueError("one local TRON2 simulator supported")
        variables = dict(os.environ, TRON2_LOG_DIR=str(context.log_dir.resolve()))
        process = SimulatorProcess("tron2", cls, sys.executable, [], variables, Path.cwd(), context.log_dir)
        return [process], 1

    def __init__(self, *, out=None, robodojo=None, xml=None, vision=False):
        self.out = Path(out) if out else Path(os.environ.get("TRON2_LOG_DIR", "results")) / uuid4().hex
        self.vision = vision
        self.args = ["--vision"] if vision else []
        for name, value in (("--robodojo", robodojo), ("--xml", xml)):
            if value is not None:
                self.args.extend([name, str(value)])
        self.worker = self.pipe = self.initial_state = None
        self.closed = False

    def open(self) -> EnvResult:
        if self.closed or self.worker is not None:
            raise RuntimeError("a fresh environment is required")
        if self.out.exists():
            raise FileExistsError(self.out)
        check_pickup(vision=self.vision)
        self.out.mkdir(parents=True, exist_ok=False)
        self.pipe, child = Pipe()
        try:
            with child:
                self.worker = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "fast_rua.envs.tron2.worker",
                        "--fd",
                        str(child.fileno()),
                        "--out",
                        str(self.out),
                        *self.args,
                    ],
                    pass_fds=(child.fileno(),),
                    stdin=subprocess.DEVNULL,
                )
            if not self.pipe.poll(self.OPEN_TIMEOUT_S - 20):
                raise TimeoutError("Kit did not return the first observation")
            self.initial_state = joint_state(*self.pipe.recv())
            images = []
            if self.vision:
                from PIL import Image

                with Image.open(self.out / "frame-0000.png") as im:
                    images.append(im.convert("RGB"))
        except BaseException:
            self.close()
            raise
        return dict(
            images=images,
            state=self.initial_state,
            actions=[],
            rewards=[],
            executed=0,
            done=False,
            instruction=INSTRUCTION,
            outcome=None,
            env_end_reason=None,
            pickup_passed=None,
            physics_steps=0,
            control_cycles=0,
        )

    def step(self, action: dict) -> EnvResult:
        if self.closed or self.initial_state is None:
            raise RuntimeError("open a fresh TRON2 environment before each macro")
        check_action(action)
        try:
            self.pipe.send(bool(action["left"]["close"]))
            code = self.worker.wait(timeout=self.STEP_TIMEOUT_S - 20)
            if code:
                raise RuntimeError(f"Kit worker exited with code {code}")
            report = json.loads((self.out / "result.json").read_text())
            if self.vision:
                offset = self.pipe.recv()
                result = terminal_result(report, action, self.initial_state, offset=offset)
                result["decision_step"] = offset
                return result
            return terminal_result(report, action, self.initial_state)
        finally:
            self.close()

    def close(self):
        self.closed = True
        if self.pipe:
            self.pipe.close()
        if self.worker and self.worker.poll() is None:
            try:
                self.worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait(timeout=5)
