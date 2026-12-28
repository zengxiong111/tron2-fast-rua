"""Visual swing decisions for a household door with a spring latch."""

from .native_single_task import request_body

TASK = (
    "Open the household door and take the whole robot into the next room. "
    "Inspect the head and wrist views. Name the door and lever colors. "
    "Decide how the door swings from your side. Visible hinge barrels or a stop behind the door "
    "suggest pulling toward you. Hidden hinges or a stop overlapping the door on your side "
    "suggest pushing away. Handle position alone cannot settle this. "
    "Keep the left hand clear. Grip the lever with the right hand and press it down to retract the spring latch. Test your chosen direction "
    "gently and keep the lever down until the latch clears the frame. Never force resistance. "
    "Follow the swing with the base, release the lever when clear, tuck the arms and drive through. "
    "Choose pull to open toward you, push to open away from you, or stop if unsafe. "
    "List the robot actions in order using short commands for gripping, pressing down, opening, releasing, tucking and entering."
)

_SWING = r'''swing ::= "\"pull\"" | "\"push\"" | "\"stop\""'''
GRAMMAR = (
    r"""root ::= "{\"door_color\":" color ",\"handle_color\":" color ",\"direction\":" swing ",\"robot_actions\":[" action ("," action)* "]}"
action ::= "\"" ("grip handle" | "press handle down" | "open door" | "release handle" | "tuck arms" | "enter room" | "stop") "\""
color ::= "\"" [A-Za-z] [A-Za-z -]* "\""
"""
    + _SWING
)
RECOVERY_GRAMMAR = (
    r"""root ::= "{\"direction\":" swing "}"
"""
    + _SWING
)


def _direction(value):
    if value not in ("push", "pull"):
        raise ValueError("no valid swing direction")
    return value


def recovery_task(previous_direction):
    """Describe the blocked probe without telling the model which action to take."""
    return (
        "Check the current head and wrist views. The gripper is holding the lever down, "
        "but the door met resistance and stayed shut during the gentle probe. "
        "A push moves the door away from you. A pull moves it toward you. "
        "If the grip or clearance is unsafe, choose stop. "
        f"The blocked direction was {_direction(previous_direction)}. "
        "Which direction remains untested? Choose that direction for a gentle probe if safe."
    )


def _query(model, images, task, grammar):
    body = request_body(model, [(images, None)], free=True, task_first=True, seed=42, task=task)
    body["grammar"] = grammar
    return body


def query(model, images):
    return _query(model, images, TASK, GRAMMAR)


def recovery_query(model, images, previous_direction):
    return _query(model, images, recovery_task(previous_direction), RECOVERY_GRAMMAR)


def parse_plan(answer):
    if not isinstance(answer, dict) or set(answer) != {"door_color", "handle_color", "direction", "robot_actions"}:
        raise ValueError("unexpected response")
    if str(answer["door_color"]).lower() not in {"teal", "turquoise", "blue", "blue-green", "green", "cyan"}:
        raise ValueError("unsupported door finish")
    if str(answer["handle_color"]).lower() not in {"gold", "yellow", "brass", "golden", "orange"}:
        raise ValueError("unsupported handle finish")
    # The decoder permits any order. Only dispatch a plan executable by the door skill.
    if answer["robot_actions"] != [
        "grip handle",
        "press handle down",
        "open door",
        "release handle",
        "tuck arms",
        "enter room",
    ]:
        raise ValueError("unsupported door action sequence")
    return _direction(answer["direction"])


def parse_recovery(answer, previous_direction):
    if not isinstance(answer, dict) or set(answer) != {"direction"}:
        raise ValueError("unexpected recovery response")
    direction = _direction(answer["direction"])
    if direction == _direction(previous_direction):
        raise ValueError("model repeated the blocked direction")
    return direction
