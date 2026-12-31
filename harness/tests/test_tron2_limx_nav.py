import json
import math

import httpx
import pytest

from rua_harness.benches.tron2.limx_nav import (
    GridPose,
    GridTransform,
    LimxNav,
    NavigationError,
    parse_chassis,
    parse_motion,
    parse_pose,
    parse_work_status,
)


def test_guide_queries_only_use_injected_client():
    calls = []

    def handle(request):
        assert request.method == "GET"
        assert request.headers["authorization"] == "Bearer example"
        calls.append((request.url.path, dict(request.url.params)))
        result = [{"mapName": "地图 1", "id": 19}] if request.url.path.startswith("/api/point/") else None
        return httpx.Response(200, json={"status": True, "data": result})

    with httpx.Client(base_url="https://nav.invalid", transport=httpx.MockTransport(handle)) as client:
        nav = LimxNav(client, "example")
        nav.switch_map("地图 1")
        nav.init_pose(GridPose(361, 304, 0))
        assert nav.points("地图 1")[0]["id"] == 19
        assert nav.navigate_id(19) is None
        nav.pause()
        nav.resume()
        nav.stop()
        nav.navigate_point(GridPose(21, 22, 90), sn="scan&check")
        with pytest.raises(ValueError):
            nav.navigate_id(True)
    assert calls == [
        ("/api/nav/switch/map", {"mapName": "地图 1"}),
        ("/api/nav/init/pose", dict(x="361", y="304", angle="0")),
        ("/api/point/get/by/mapname", {"mapName": "地图 1"}),
        ("/api/nav/task/point/id", dict(id="19", followRoadNet="true", forceChargingStart="false")),
        ("/api/nav/task/pause", {}),
        ("/api/nav/task/resume", {}),
        ("/api/nav/task/stop", {}),
        (
            "/api/nav/task/point",
            dict(x="21", y="22", angle="90", sn="scan&check", followRoadNet="false", forceChargingStart="false"),
        ),
    ]


@pytest.mark.parametrize("status", [False, None, "true", 1])
def test_reject_http_200_with_business_failure_or_nonboolean(status):
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"status": status}))
    with httpx.Client(base_url="https://nav.invalid", transport=transport) as client, pytest.raises(NavigationError):
        LimxNav(client, "example").navigate_id(19)


def test_no_automatic_redirect_of_motion():
    transport = httpx.MockTransport(lambda req: httpx.Response(302, headers={"location": "/next"}))
    with (
        httpx.Client(base_url="https://nav.invalid", transport=transport, follow_redirects=True) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        LimxNav(client, "example").navigate_id(19)


def event(**data):
    return json.dumps({"status": True, "data": data}).encode()


@pytest.mark.parametrize("down,expected_y", [(True, -3), (False, 1)])
def test_grid_pose_conversion(down, expected_y):
    transform = GridTransform(x0_m=-2, y0_m=-1, resolution_m=0.05, y_down=down)
    pose = parse_pose(event(position=dict(x=80, y=40), angle=90))
    metric = transform.to_metric(pose)
    assert metric == pytest.approx((2, expected_y, -math.pi / 2))
    assert transform.to_grid(*metric) == pose
    assert transform.to_metric(GridPose(0, 0, 360))[2] == 0


def test_bad_pose_and_ambiguous_arrivals():
    with pytest.raises(ValueError):
        parse_pose(event(position=dict(x=1, y=2), angle=float("nan")))
    with pytest.raises(NavigationError):
        parse_pose('{"status":false}')
    for code in (200, 204, 221, 222):
        frame = event(mapName="0716", robotNavDetailStatus=code, point=dict(sn="scan"))
        status = parse_work_status(frame)
        assert status.matches_arrival("0716", "scan") is (code == 221)
        assert not status.matches_arrival("0716", "other")
        assert not status.matches_arrival("other", "scan")
    assert not parse_work_status(event(mapName="0716", robotNavDetailStatus=221)).matches_arrival("0716", "scan")


def test_system_status_is_distinct_from_request_status():

    for value in (0, 1, 2, 99):
        data = dict(ctrlMode=dict(value=1), status=dict(value=value), vol=24.7)
        status = parse_chassis(json.dumps(dict(status=True, data=data)))
        if value:
            with pytest.raises(NavigationError):
                status.require_normal()
        else:
            status.require_normal()
    motion = parse_motion(json.dumps(dict(status=True, data=dict(linear=0.09, angular=-0.12))))
    assert motion.angular_rad_s == -0.12 and motion.linear_m_s == 0.09
