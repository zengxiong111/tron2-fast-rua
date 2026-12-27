"""Use the harness camera tools on synchronized optical RGB-D frames in base_Link."""

import numpy as np

from ...errors import Refused
from ...robot.results import Mask, Thing, mask_items
from ...vision.cameras import Camera, check_cam
from ...vision.rgbd import FAR, NEAR, DepthScene, DepthView, _pixel
from ..armhost import ArmHost


def camera_capture(step, observation, T_world_base, frames):
    """Match the deployment observer's report using simulation time at exposure."""
    cameras = {}
    for name, frame in frames.items():
        depth = frame.depth_m
        stamp = round(frame.capture_time_s * 1e9)
        cameras[name] = dict(
            timestamp_ns=stamp,
            depth_timestamp_ns=stamp,
            joint_skew_ms=0,
            rgb_depth_skew_ms=0,
            frame_id=f"{frame.capture_time_s}/{name}",
            image_size=list(depth.shape[::-1]),
            camera_in_base_cv=frame.T_world_camera,
            rectified_intrinsics=frame.K,
            valid_depth_fraction=float(((depth > NEAR) & (depth < FAR)).mean()),
        )
    return dict(
        kind="camera_capture",
        step=step,
        capture_step=observation.step_id,
        capture_time_s=observation.sim_time_s,
        T_world_base=T_world_base,
        cameras=cameras,
    )


class ObservationHost(ArmHost):
    public = ("look", "measure", "find", "to_world", "to_pixel", "camera", "image", "things")
    cams = ("head", "left_wrist", "right_wrist")

    def __init__(self, session, settings, log, attach):
        # ArmHost's motion methods and their single-arm state are never dispatched.
        super().__init__(session, {"start": {"tcp": np.eye(4)}}, log=log, attach=attach)
        self.check_cam = check_cam
        if settings.sam3_url:
            self.scene = DepthScene(settings.sam3_url, cams=list(self.cams), check_cam=self.check_cam, log=log)
            self.scene.bind(self.views)

    def _refresh(self):
        # Pin the latest synchronized exposure for projection and SAM3.
        # Explicit image requests may refresh even while the arm is idle.
        if self.session.dynamic:
            self._views = None

    def _image(self, cam):
        self._refresh()
        return super()._image(cam)

    def views(self, cams=None):
        step = self.session.step
        if self._views is None or self._views[0] != step:
            frames = self.session.backend.frames()
            if set(frames) != set(self.cams) or len({f.capture_time_s for f in frames.values()}) != 1:
                raise ValueError("expected three synchronized TRON2 RGB-D views")
            views = {}
            for name in self.cams:
                frame = frames[name]
                h, w = frame.depth_m.shape
                if frame.rgb.shape != (h, w, 3) or frame.rgb.dtype != np.uint8:
                    raise ValueError(f"inconsistent RGB and depth for {name}")
                camera = Camera.from_cv(name, frame.K, frame.T_world_camera, w, h)
                views[name] = DepthView(
                    name,
                    frame.rgb,
                    frame.depth_m,
                    camera,
                    np.zeros((h, w), bool),
                    step=step,
                    frame_id=f"{frame.capture_time_s}/{name}",
                )
            self._views = step, views
        views = self._views[1]
        return views if cams is None else {name: views[name] for name in cams}

    def _image_pixel(self, cam, xy):
        camera = self.views()[self.check_cam(cam)].camera
        x, y = _pixel(xy, "to_world: give a pixel (x, y)")
        if not (0 <= x < camera.width and 0 <= y < camera.height):
            raise Refused(
                f"to_world: pixel ({x:g}, {y:g}) is outside {camera.name} image ({camera.width} × {camera.height})"
            )
        return x, y

    def _to_world(self, cam, xy, *, z=None, pair=None):
        # Deployment checks both pixels even for plane intersections and triangulation.
        if pair is not None:
            if z is not None:
                raise Refused("to_world: z and pair are mutually exclusive")
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise Refused("to_world: pair must be (camera, (x, y))")
            pair = pair[0], self._image_pixel(*pair)
        return super()._to_world(cam, self._image_pixel(cam, xy), z=z, pair=pair)

    def _current(self, masks):
        for item in mask_items(masks):
            if isinstance(item, Thing):
                self._current(item.masks)
            elif isinstance(item, Mask) and item.frame_id != self.views()[self.check_cam(item.cam)].frame_id:
                raise Refused("Stale mask. Find the object again after moving.")

    def _look(self, *args, masks=None, **kwargs):
        if masks is None:
            self._refresh()
        self._current(masks)
        return super()._look(*args, masks=masks, **kwargs)

    def _measure(self, target, *, cams="auto"):
        if isinstance(target, (Mask, list, tuple)):
            self._current(target)
        return super()._measure(target, cams=cams)
