"""Opt-in LimX navigation protocol adapter, independent of the DAM drive tool.

Guide §§5.2, 5.3, 6.2 and 6.4 (https://www.limxdynamics.com/zh/documents/913377538636648448).
The caller owns the authenticated session lifetime and WebSocket subscriptions.
No implicit network client, destination, credential lookup or motion retries.
"""

import json
import math
from dataclasses import dataclass

import httpx

POSE_PATH = "/real_time_pose"
WORK_STATUS_PATH = "/real_time_work_status"


class NavigationError(RuntimeError):
    """A rejected operation or malformed navigation response."""


def _data(body):
    if not isinstance(body, dict) or type(body.get("status")) is not bool:
        raise NavigationError("missing Boolean navigation status")
    if not body["status"]:
        raise NavigationError(f"navigation rejected ({body.get('errCode')}): {body.get('msg')}")
    return body.get("data")


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a non-empty string")
    return value


def _finite(*numbers):
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in numbers):
        raise ValueError("expected finite numeric values")


@dataclass(frozen=True)
class GridPose:
    x: float
    y: float
    angle: float  # clockwise degrees from +x

    def __post_init__(self):
        _finite(self.x, self.y, self.angle)
        if not 0 <= self.angle <= 360:
            raise ValueError("angle outside [0, 360] degrees")


@dataclass(frozen=True, kw_only=True)
class GridTransform:
    """Calibrate grid (0,0) in map metres, including any row or half-cell offset.

    The guide locates the image's lower left corner. The caller must provide the
    actual sample origin and row direction for the firmware in use.
    """

    x0_m: float
    y0_m: float
    resolution_m: float
    y_down: bool

    def __post_init__(self):
        _finite(self.x0_m, self.y0_m, self.resolution_m)
        if self.resolution_m <= 0 or type(self.y_down) is not bool:
            raise ValueError("expected positive resolution and explicit row direction")

    def to_metric(self, pose: GridPose) -> tuple[float, float, float]:
        """Return map x, y and counterclockwise yaw in radians."""
        return (
            self.x0_m + pose.x * self.resolution_m,
            self.y0_m + (-pose.y if self.y_down else pose.y) * self.resolution_m,
            math.remainder(-math.radians(pose.angle), math.tau),
        )

    def to_grid(self, x_m: float, y_m: float, yaw_rad: float) -> GridPose:
        _finite(x_m, y_m, yaw_rad)
        y = (y_m - self.y0_m) / self.resolution_m
        return GridPose((x_m - self.x0_m) / self.resolution_m, -y if self.y_down else y, -math.degrees(yaw_rad) % 360)


@dataclass(frozen=True)
class WorkStatus:
    map_name: str
    detail: int
    point_sn: str | None

    def matches_arrival(self, map_name: str, sn: str) -> bool:
        """Match a fresh event only. Caller must discard earlier task events.

        The sample uses 204 while the table specifies 221. Never infer arrival
        from translated text, an ambiguous code or HTTP acceptance.
        """
        return self.detail == 221 and self.map_name == _text(map_name) and self.point_sn == _text(sn)


def _event(frame: str | bytes):
    data = _data(json.loads(frame))
    if not isinstance(data, dict):
        raise NavigationError("expected a WebSocket data object")
    return data


def parse_pose(frame: str | bytes) -> GridPose:
    data = _event(frame)
    pos = data.get("position")
    if not isinstance(pos, dict):
        raise NavigationError("expected grid position")
    return GridPose(pos.get("x"), pos.get("y"), data.get("angle"))


def parse_work_status(frame: str | bytes) -> WorkStatus:
    data = _event(frame)
    point = data.get("point")
    detail = data.get("robotNavDetailStatus")
    if type(detail) is not int or (point is not None and not isinstance(point, dict)):
        raise NavigationError("invalid navigation detail or point")
    sn = point.get("sn") if point else None
    return WorkStatus(_text(data.get("mapName")), detail, _text(sn) if sn not in (None, "") else None)


class LimxNav:
    """HTTP commands return only after acceptance. Arrival needs a separate event.

    Pass a dedicated httpx.Client with a trusted base_url. For offline checks use
    httpx.MockTransport. The firmware uses GET even for motion commands.
    """

    def __init__(self, client: httpx.Client, token: str):
        self._client = client
        self._token = _text(token)

    def _get(self, path, **params):
        response = self._client.get(
            path,
            params=params,
            headers={"Authorization": f"Bearer {self._token}", "Cache-Control": "no-store"},
            follow_redirects=False,
        )
        response.raise_for_status()
        return _data(response.json())

    def switch_map(self, name: str) -> None:
        self._get("/api/nav/switch/map", mapName=_text(name))

    def points(self, map_name: str) -> list[dict]:
        data = self._get("/api/point/get/by/mapname", mapName=_text(map_name))
        if not isinstance(data, list) or any(not isinstance(p, dict) or p.get("mapName") != map_name for p in data):
            raise NavigationError("invalid point list or unexpected map")
        return data

    def init_pose(self, pose: GridPose) -> None:
        self._get("/api/nav/init/pose", x=pose.x, y=pose.y, angle=pose.angle)

    def navigate_id(self, point_id: int, *, follow_road_net: bool = True) -> None:
        if type(point_id) is not int or point_id <= 0 or type(follow_road_net) is not bool:
            raise ValueError("expected a positive point ID and Boolean route option")
        self._get("/api/nav/task/point/id", id=point_id, followRoadNet=follow_road_net, forceChargingStart=False)

    def navigate_point(self, pose: GridPose, *, sn: str, follow_road_net: bool = False) -> None:
        if type(follow_road_net) is not bool:
            raise ValueError("expected a Boolean route option")
        self._get(
            "/api/nav/task/point",
            x=pose.x,
            y=pose.y,
            angle=pose.angle,
            sn=_text(sn),
            followRoadNet=follow_road_net,
            forceChargingStart=False,
        )

    def pause(self) -> None:
        self._get("/api/nav/task/pause")

    def resume(self) -> None:
        self._get("/api/nav/task/resume")

    def stop(self) -> None:
        self._get("/api/nav/task/stop")


SYSTEM_PATH = "/chassis/sys_status"
MOTION_PATH = "/chassis/motion"


@dataclass(frozen=True)
class ChassisStatus:
    control_mode: int
    status: int
    voltage_v: float

    def require_normal(self):
        """Reject fault indications. This snapshot is not a hardware interlock."""
        if self.status != 0:
            raise NavigationError({1: "emergency stop", 2: "chassis fault"}.get(self.status, "unknown chassis status"))


def parse_chassis(frame: str | bytes) -> ChassisStatus:
    data = _event(frame)

    def code(field):
        obj = data.get(field)
        if not isinstance(obj, dict) or type(obj.get("value")) is not int:
            raise NavigationError("missing chassis status code")
        return obj["value"]

    voltage = data.get("vol")
    _finite(voltage)
    return ChassisStatus(code("ctrlMode"), code("status"), voltage)


@dataclass(frozen=True)
class Motion:
    linear_m_s: float
    angular_rad_s: float


def parse_motion(frame: str | bytes) -> Motion:
    data = _event(frame)
    linear, angular = data.get("linear"), data.get("angular")
    _finite(linear, angular)
    return Motion(linear, angular)
