"""Use the harness camera tools on synchronized optical RGB-D frames in base_Link."""

import numpy as np

from ...errors import Refused
from ...robot.results import Mask, Thing, mask_items
from ...vision.cameras import Camera, check_cam
from ...vision.rgbd import DepthScene, DepthView
from ..armhost import ArmHost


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
                stamp = frame.capture_time_s if self.session.dynamic else step
                views[name] = DepthView(
                    name,
                    frame.rgb,
                    frame.depth_m,
                    camera,
                    np.zeros((h, w), bool),
                    step=step,
                    frame_id=f"{stamp}/{name}",
                )
            self._views = step, views
        views = self._views[1]
        return views if cams is None else {name: views[name] for name in cams}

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
