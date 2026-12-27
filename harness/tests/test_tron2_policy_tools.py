"""The JSON fallback invokes the same simulator proxy, one decision at a time."""

import json
from unittest.mock import Mock

import numpy as np
import pytest

from rua_harness.benches.tron2.policy_tools import dispatch, parse_action
from rua_harness.benches.tron2.proxy import Robot
from rua_harness.kernel.host import CallFailed
from rua_harness.robot.results import Grip, Move, Picture, Spot, Waited


@pytest.mark.parametrize("raw", [
    "", "robot.home()", 'Here is my decision: {"tool":"state"}',
    '[{"tool":"state"},{"tool":"home"}]', '{"tool":"state"} {"tool":"state"}',
    '{"tool":"state","tool":"goto"}', '{"tool":"state","args":null}',
    '{"tool":"gripper","args":{"arm":"left","opening":0,"opening":1}}',
    '{"tool":"state","then":"home"}', '{"tool":"home"}', '{"tool":"__class__"}',
    '{"tool":"backend.evaluation"}', '{"tool":"_call"}', '{"tool":"python","args":{"code":"pass"}}',
    '{"tool":"wait","args":{"n":true}}', '{"tool":"wait","args":{"n":201}}',
    '{"tool":"gripper","args":{"arm":"right","opening":0,"force":false}}',
    '{"tool":"gripper","args":{"arm":"right","opening":false}}',
    '{"tool":"goto","args":{"arm":"left"}}',
    '{"tool":"goto","args":{"arm":"left","xyz":[0,0,NaN]}}',
    '{"tool":"goto","args":{"arm":"left","xyz":[0,0,1e9999]}}',
    '{"tool":"goto","args":{"arm":"left","by":[0,0,true]}}',
    '{"tool":"goto","args":{"arm":"left","xyz":[0,0,0],"dry_run":"false"}}',
    '{"tool":"goto","args":{"arm":"left","xyz":[0,0,0],"contact":true}}',
    '{"tool":"look","args":{"cams":["head","head"]}}',
    '{"tool":"to_world","args":{"cam":"head","xy":[640,0]}}',
    '{"tool":"finish","args":{"status":"done","summary":" "}}',
    '{"tool":"finish","args":{"status":"done","summary":"ok","success":true}}',
    "[" * 1600 + "]" * 1600, " " * 4097,
])
def test_untrusted_text_cannot_trigger_motion(raw):
    call = Mock()
    with pytest.raises(ValueError):
        dispatch(Robot(call), raw)
    call.assert_not_called()


def test_single_motion_no_implicit_followup():
    point = (.4, .15, -.3)
    angles = (90, -90, 0)
    call = Mock(return_value=Move("left", True, False, point, angles, point, angles, dry_run=True))
    raw = '{"tool":"goto","args":{"arm":"left","by":[0,0,0.01],"yaw":-90,"dry_run":true}}'
    result = dispatch(Robot(call), raw)
    assert parse_action(raw) == (result.tool, result.args)
    assert result.result["ok"] and result.result["dry_run"] and result.image is None
    call.assert_called_once()
    name, positional, options = call.call_args.args
    assert name == "goto" and positional == ("left", None)
    assert options["dry_run"] and options["by"] == [0, 0, .01] and options["yaw"] == -90
    call.side_effect = CallFailed("NotExecuted", "collision check")
    with pytest.raises(CallFailed, match="collision check"):
        dispatch(Robot(call), raw)
    assert call.call_count == 2


def test_robot_api_and_separate_image_channel():
    call = Mock(return_value=Grip("right", .5, .0425, None))
    robot = Robot(call)
    gripper = dispatch(robot, '{"tool":"gripper","args":{"arm":"right","opening":0.5,"speed":34,"force":72}}')
    call.assert_called_once_with("gripper", ("right", .5), {"speed": 34, "force": 72})
    assert gripper.result["holding"] is None
    call.return_value = Waited(20, 100)
    assert dispatch(robot, '{"tool":"wait","args":{"n":20}}').result["steps"] == 20
    call.return_value = Picture(["head"], "head")
    assert dispatch(robot, '{"tool":"look","args":{"cams":"head","grid":true}}').image is None
    call.return_value = np.zeros((480, 640, 3), np.uint8)
    view = dispatch(robot, '{"tool":"image"}')
    assert view.image is call.return_value and view.result == {"cam": "head", "shape": [480, 640, 3]}
    call.return_value = Spot((.4, .1, -.3), "head", (231, 404), "depth")
    point = dispatch(robot, '{"tool":"to_world","args":{"cam":"head","xy":[231,404]}}')
    assert point.result["xyz"] == (.4, .1, -.3)
    json.dumps(point.result, allow_nan=False)


def test_state_is_allowlisted_and_finish_never_scores_or_moves():
    arm = dict(tcp_m=[0, 0, 0], pitch_yaw_roll_deg=[90, 0, 0], opening=.2, requested_opening=0,
               width_m=.01, joints_rad=[0]*7, holding=None, home_dist_m=0, home_turn_deg=0, contacts=2,
               carry_estimates=[], red_block_m="private", pad_forces_n="private")
    call = Mock(return_value=dict(left=arm, right=arm, step=2, step_limit=100, table_z=-.48,
                                  head=dict(joints_rad=[.78, 0], hidden="private"), evaluation="private"))
    robot = Robot(call)
    observation = dispatch(robot, '{"tool":"state"}').result
    assert observation["left"]["contacts"] == 2 and "private" not in json.dumps(observation)
    done = dispatch(robot, '{"tool":"finish","args":{"status":"done","summary":"Observed."}}')
    assert done.result == {"status": "done", "summary": "Observed."}
    call.assert_called_once_with("state", (), {})
