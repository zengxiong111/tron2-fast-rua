"""One JSON decision per model turn for the simulated TRON2 robot.

The host supplies the simulation proxy and owns perception, records and the
stopping rule. No expression evaluation, call chains or implicit next actions.
"""

import json
from dataclasses import asdict, dataclass

import numpy as np

# Required keys, optional keys. Only these public proxy operations are reachable.
_SCHEMA = {
    "state": ((), ()),
    "task": ((), ()),
    "image": ((), ("cam",)),
    "look": ((), ("cams", "grid", "tile")),
    "camera": ((), ("cam",)),
    "to_world": (("cam", "xy"), ("z",)),
    "to_pixel": (("xyz",), ("cam",)),
    "goto": (("arm",), ("xyz", "by", "pitch", "yaw", "roll", "path", "dry_run", "gentle", "grip")),
    "gripper": (("arm", "opening"), ("speed", "force")),
    "home": (("arm",), ()),
    "wait": (("n",), ()),
    "finish": (("status", "summary"), ()),
}
_CAMERAS = ("head", "left_wrist", "right_wrist")


@dataclass
class ToolResult:
    tool: str
    args: dict
    result: dict
    image: np.ndarray | None = None


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate JSON key")
    return data


def _number(x, limit):
    return type(x) in (int, float) and abs(x) <= limit


def _valid(key, value, tool):
    if key == "arm":
        return value in ("left", "right") or (tool == "home" and value == "both")
    if key in ("xyz", "by"):
        return isinstance(value, list) and len(value) == 3 and all(_number(x, 10) for x in value)
    if key in ("pitch", "yaw", "roll"):
        return _number(value, 360)
    if key in ("grid", "tile", "dry_run", "gentle"):
        return type(value) is bool
    if key in ("grip", "opening"):
        return value in ("open", "close") or (_number(value, 1) and value >= 0)
    if key in ("speed", "force"):
        return type(value) is int and 0 <= value <= 100
    if key == "n":
        return type(value) is int and 1 <= value <= 200
    if key == "path":
        return value in ("line", "swing", "auto")
    if key == "cam":
        return value in _CAMERAS
    if key == "cams":
        if isinstance(value, list):
            return 1 <= len(value) <= 3 and all(v in _CAMERAS for v in value) and len(set(value)) == len(value)
        return value == "all" or value in _CAMERAS
    if key == "xy":
        return (isinstance(value, list) and len(value) == 2
                and all(_number(x, size) and 0 <= x < size for x, size in zip(value, (640, 480))))
    if key == "z":
        return _number(value, 10)
    if key == "status":
        return value in ("done", "stuck", "keep_partial", "no_budget")
    if key == "summary":
        return isinstance(value, str) and bool(value.strip()) and len(value) <= 2048
    return False


def parse_action(raw: str) -> tuple[str, dict]:
    """Validate the complete turn before invoking the robot, including nested keys."""
    if not isinstance(raw, str) or not 0 < len(raw) <= 4096:
        raise ValueError("expected one JSON object of at most 4096 characters")
    try:
        doc = json.loads(raw, object_pairs_hook=_unique)
    except RecursionError as exc:
        raise ValueError("JSON nesting too deep") from exc
    if not isinstance(doc, dict) or doc.keys() - {"tool", "args"}:
        raise ValueError('expected {"tool":"name","args":{...}}')
    tool, args = doc.get("tool"), doc.get("args", {})
    if not isinstance(tool, str) or tool not in _SCHEMA or not isinstance(args, dict):
        raise ValueError("unknown tool or invalid args object")
    required, optional = _SCHEMA[tool]
    if set(required) - args.keys() or args.keys() - set(required + optional):
        raise ValueError(f"{tool} requires {required} and accepts optional keys {optional}")
    if tool == "goto" and "xyz" not in args and "by" not in args:
        raise ValueError("goto requires xyz or by in base_Link metres")
    for key, value in args.items():
        if not _valid(key, value, tool):
            raise ValueError(f"invalid {tool} argument {key}")
    return tool, args


def _observation(state):
    result = dict(step=state.step, step_limit=state.step_limit, table_z=state.table_z,
                  head={"joints_rad": state.head["joints_rad"]})
    for side in ("left", "right"):
        arm = state[side]
        result[side] = dict(at=arm.at, angles=arm.angles, joints=arm.joints, opening=arm.gripper,
                            width_m=arm.width_m, holding=arm.holding, contacts=arm.feedback.get("contacts"))
    return result


def dispatch(robot, raw: str) -> ToolResult:
    """Invoke exactly one validated call. look uses the session's image attachment hook."""
    tool, args = parse_action(raw)
    image = None
    if tool == "finish":
        result = args.copy()
    elif tool == "state":
        result = _observation(robot.state())
    elif tool == "task":
        result = asdict(robot.task)
    elif tool == "image":
        image = robot.image(**args)
        result = dict(cam=args.get("cam", "head"), shape=list(image.shape))
    elif tool == "to_pixel":
        result = dict(xy=robot.to_pixel(**args))
    else:
        # The closed schema above excludes private, nested and non-robot operations.
        reply = getattr(robot, tool)(**args)
        result = asdict(reply)
        if tool in ("goto", "home"):
            result["ok"] = reply.ok
    return ToolResult(tool, args, result, image)
