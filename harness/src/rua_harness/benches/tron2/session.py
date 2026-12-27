"""TRON2 simulation session. Only the host can reach the MuJoCo backend."""

from copy import deepcopy

from ...kernel.host import CallFailed, Stop
from ...robot.results import TaskInfo
from ...runtime.episode import Episode
from ...runtime.session import Session
from .vision import ObservationHost


class Tron2Episode(Episode):
    def _setup(self):
        super()._setup()
        isolation = self.kernel.sandbox_note
        if "files limited" not in isolation or "no network" not in isolation:
            raise RuntimeError(f"TRON2 cells require the Linux filesystem and network sandbox ({isolation})")


class Tron2Session(Session):
    bench = "tron2"
    proxy = "rua_harness.benches.tron2.proxy"

    def __init__(self, backend, instruction):
        self.dynamic = getattr(backend, "dynamic", False)
        task_name = "tron2_pickup" if self.dynamic else "tron2_sim"
        super().__init__({"task_name": task_name, "instruction": instruction})
        self.backend = backend
        self.host = None

    def prompt_variant(self):
        return "dynamic" if self.dynamic else None

    @property
    def instruction(self):
        return self.info["instruction"]

    def open(self, settings, rec, attach):
        self.rec = rec
        self.initial = self.backend.state()
        rec.state(self.initial)
        if hasattr(self.backend, "record_cameras"):
            self.backend.record_cameras(rec)
        self.host = ObservationHost(self, settings, rec.event, attach)
        self.perception = self.host.scene is not None
        self.first = self.host.pictures()

    @property
    def step(self):
        return self.backend.step

    @property
    def step_limit(self):
        return self.backend.step_limit

    @property
    def over(self):
        return self.step >= self.step_limit

    def over_text(self):
        return "The TRON2 simulation has exhausted its action budget."

    def _task(self):
        start = {
            arm: (tuple(self.initial[arm]["tcp_m"]), tuple(self.initial[arm]["pitch_yaw_roll_deg"]))
            for arm in ("left", "right")
        }
        return TaskInfo(self.instruction, self.step, self.step_limit, start, self.info["task_name"])

    def dispatch(self, name, args, kwargs):
        if self.over:
            raise Stop(self.over_text())
        if name in self.host.public:
            return self.host.dispatch(name, args, kwargs)
        if name == "task":
            return self._task()
        drive = name == "drive" and getattr(self.backend, "mobile", False)
        if not drive and name not in ("state", "goto", "gripper", "home", "wait"):
            raise CallFailed("RobotError", f"robot.{name} is unavailable")
        before = self.step
        try:
            result = getattr(self.backend, name)(*args, **kwargs)
        except (TypeError, ValueError) as exc:
            raise CallFailed(type(exc).__name__, str(exc)) from exc
        finally:
            if before != self.step:
                self.rec.state(self.backend.state())
        return result

    def start_pictures(self):
        return list(self.first.items())

    def frames(self):
        return self.host.pictures()

    def card(self, settings):
        sam = "available" if self.perception else "disabled (use look and to_world)"
        if self.dynamic:
            mode = (
                "Dynamic simulation. Use the left hand to pick up the movable red cube (40 mm per side). "
                "The blue block is fixed. At the end, both left fingers must have maintained contact with "
                "the red cube while it stayed at least 60 mm above its starting height for the last 0.5 s. "
                "Check the images and robot.state().left['contacts']. The score is computed only at the end. "
                "Each step is 40 ms. A separate gripper action costs at least 12 steps."
            )
        else:
            mode = (
                "Both colored blocks are fixed. Only rehearse approaches. Grasp and transport cannot be verified. "
                "Each step is 40 ms. Standalone gripper costs 12 steps. There is no automatic task judge."
            )
        card = (
            f"# TRON2 simulation\n\n{self._task()}\n"
            f"Table z = {self.initial['table_z']} m in base_Link. Head joints (rad) {self.initial['head']['joints_rad']}.\n"
            "Pictures 1–3 show head, left_wrist and right_wrist. All have rendered depth. "
            f"find and measure are {sam}.\n{mode}"
        )
        return card, dict(
            self.info,
            table_z=self.initial["table_z"],
            perception=self.perception,
            cameras=list(self.first),
            step_limit=self.step_limit,
        )

    def tools(self):
        tools = deepcopy(super().tools())
        finish = next(t["function"] for t in tools if t["function"]["name"] == "finish")
        finish["description"] = "End the simulation and report what you verified in English."
        status = finish["parameters"]["properties"]["status"]
        status["enum"].insert(0, "done")
        status["description"] = "Use done for a completed task or give your reason for stopping."
        return tools

    def nudge_text(self):
        return "Use python to continue, or finish with a report of what you observed."

    def finished_text(self):
        return "Session ended and report recorded."

    @property
    def verdict(self):
        return {"step": self.step, "step_limit": self.step_limit}

    def conclude(self, timeout_s):
        return self.verdict

    def report(self, finish):
        result = {
            "success": None,
            "evaluation": {"source": "none"},
            "agent_report": finish,
            "motion_backend": "mujoco",
            "prompt_version": "tron2",
        }
        if self.dynamic:
            # Keep the score out of the verdict and every model-facing reply.
            evaluation = self.backend.evaluation()
            result.update(
                success=evaluation["success"],
                evaluation=evaluation,
                motion_backend="mujoco_dynamic",
                prompt_variant=self.prompt_variant(),
            )
        return result

    def close(self):
        try:
            if self.host is not None and self.host.scene is not None:
                self.host.scene.close()
        finally:
            self.backend.close()
