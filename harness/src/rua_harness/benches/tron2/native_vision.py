"""Propose raised metal disks and free tabletop regions from one optical RGB-D exposure.

Depth is optical Z in metres. T_world_cv maps OpenCV coordinates into a Z-up
frame. No scene model, object labels, robot state or fixture layout is required.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Candidate:
    pixel: tuple[int, int]
    xyz: tuple[float, float, float]
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 with exclusive upper bounds
    radius_m: float
    confidence: float  # ranking heuristic, not a calibrated probability


def _geometry(depth, K, T_world_cv):
    d = np.asarray(depth, dtype=float)
    if d.ndim == 3 and d.shape[-1] == 1:
        d = d[..., 0]
    k, t = np.asarray(K, float), np.asarray(T_world_cv, float)
    if not d.size or d.ndim != 2 or k.shape != (3, 3) or t.shape != (4, 4):
        raise ValueError("expected H×W depth, 3×3 K and 4×4 T_world_cv")
    if not (np.isfinite(k).all() and np.isfinite(t).all()) or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError("invalid optical calibration")
    return d, t[:3, :3] @ np.linalg.inv(k), t[:3, 3]


def unproject(pixel, depth, K, T_world_cv):
    """Return the measured world point at the nearest depth sample."""
    d, rays, origin = _geometry(depth, K, T_world_cv)
    u, v = (int(round(p)) for p in pixel)
    if not (0 <= u < d.shape[1] and 0 <= v < d.shape[0]):
        raise ValueError("pixel outside image")
    z = d[v, u]
    if not np.isfinite(z) or z <= 0:
        raise ValueError("no depth at pixel")
    return tuple(map(float, origin + z * (rays @ [u, v, 1])))


def _planes(z):
    # Horizontal surfaces form modes in the height of locally flat samples.
    valid = np.isfinite(z)
    h = np.where(valid, z, 0).astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    flat = valid & ((cv2.dilate(h, kernel) - cv2.erode(h, kernel)) < 0.003)
    heights, count = np.unique(np.round(h[flat], 3), return_counts=True)
    used = []
    for i in np.argsort(-count)[:48]:
        if count[i] < 10 or any(abs(heights[i] - level) < 0.004 for level in used):
            continue
        used.append(heights[i])
        mask = valid & (abs(h - heights[i]) < 0.002)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        for label, (x, y, w, hgt, size) in enumerate(stats[1:], 1):
            if size < 30 or min(w, hgt) < 4:
                continue
            box = np.s_[y : y + hgt, x : x + w]
            region = labels[box] == label
            if np.count_nonzero(flat[box] & region) < 10:
                continue
            yield box, region, tuple(map(int, (x, y, x + w, y + hgt)))


def _disk(points, color):
    # Fit in metric XY, where a tilted camera's ellipse becomes a circle.
    hull = cv2.convexHull(points)
    if len(hull) < 6:
        return None
    center, axes, _ = cv2.fitEllipse(hull)
    radius = sum(axes) / 4
    if not 0.0225 <= radius <= 0.055 or min(axes) < 0.80 * max(axes):
        return None
    distances = np.linalg.norm(points - center, axis=1)
    if np.mean(distances < radius * 0.5) < 0.14:
        return None  # annular fixtures and occluded centres
    residual = np.mean(abs(np.linalg.norm(hull[:, 0] - center, axis=1) / radius - 1))
    neutral = 1 - np.ptp(color) / max(1, color.max())
    if residual > 0.10 or neutral < 0.5:
        return None
    return center, radius, 0.5 * neutral + 0.5 * (1 - 10 * residual)


def _table(points, color, region, bbox, projection, *, hint, halfspace=None):
    minimum = 0.004 if hint else 0.060
    # Warp the visible support mask onto a metric grid. Keep occlusions as
    # holes so that a large bounding box alone cannot imply placement space.
    lo = points.min(axis=0)
    extent = points.max(axis=0) - lo
    if min(extent) < 2 * minimum:
        return None
    scale = max(0.002, max(extent) / 720)
    size = tuple(np.ceil(extent / scale).astype(int) + 3)
    xy = np.array([[scale, 0, lo[0] - scale], [0, scale, lo[1] - scale], [0, 0, 1]])
    crop = np.array([[1, 0, -bbox[0]], [0, 1, -bbox[1]], [0, 0, 1]])
    mask = cv2.warpPerspective(
        region.astype(np.uint8), crop @ projection @ xy, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
    )
    mask[[0, -1], :] = mask[:, [0, -1]] = 0
    clear = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    if halfspace is not None:
        # Keep only landing centres that leave room for the camera above
        # the carried part. The physical disk can still occupy the border.
        nx, ny, edge = halfspace
        rows, cols = np.ogrid[: clear.shape[0], : clear.shape[1]]
        blocked = nx * (lo[0] + scale * (cols - 1)) + ny * (lo[1] + scale * (rows - 1)) > edge
        clear[blocked] = 0
    peak = float(clear.max())
    if peak < minimum / scale:
        return None
    # Break ties on long tables in favour of the visible centre.
    yy, xx = np.nonzero(clear >= max(peak - 1, minimum / scale))
    i = np.argmin((xx - size[0] / 2) ** 2 + (yy - size[1] / 2) ** 2)
    center = lo + scale * (np.array([xx[i], yy[i]]) - 1)
    radius = float(clear[yy[i], xx[i]]) * scale
    warmth = np.clip((color[0] - color[2]) / max(1, color.max()) * 3, 0, 1)
    return center, radius, 0.6 * min(radius / 0.15, 1) + 0.4 * warmth


def detect(rgb, depth, K, T_world_cv, *, kind="puck", limit=6, halfspace=None):
    """Return ranked RGB-D proposals. An empty list calls for another view."""
    d, rays, origin = _geometry(depth, K, T_world_cv)
    if rgb.dtype != np.uint8 or rgb.shape != (*d.shape, 3):
        raise ValueError("expected uint8 RGB aligned with depth")
    if kind not in ("puck", "table", "hint") or type(limit) is not int or limit < 1:
        raise ValueError("expected puck, table or hint and a positive limit")
    v, u = np.indices(d.shape)
    directions = np.stack((u, v, np.ones_like(u)), axis=-1) @ rays.T
    cloud = origin + directions * np.where(np.isfinite(d) & (d > 0), d, np.nan)[..., None]
    z = cloud[..., 2]
    surface = z
    if kind != "puck":
        # Isolate warm wood even where a shelf of the same height touches it in the image.
        r, g, b = rgb.astype(np.float32).transpose(2, 0, 1)
        warm = (r >= 25) & (r - b >= 0.13 * r) & (r > g) & (g > b)
        warm = cv2.morphologyEx(warm.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        surface = np.where(warm, z, np.nan)
    camera = np.linalg.inv(rays)
    found = []
    for box, region, bbox in _planes(surface):
        points = cloud[box][region]
        level = float(np.median(points[:, 2]))
        if level >= origin[2]:
            continue
        xy = points[:, :2].astype(np.float32)
        color = np.median(rgb[box][region], axis=0)
        projection = camera @ np.array([[1, 0, -origin[0]], [0, 1, -origin[1]], [0, 0, level - origin[2]]])
        if kind == "puck":
            item = _disk(xy, color)
        else:
            item = _table(xy, color, region, bbox, projection, hint=kind == "hint", halfspace=halfspace)
        if item is None:
            continue
        center, radius, score = item
        u0, v0, w = projection @ [*center, 1]
        x, y = int(round(u0 / w)), int(round(v0 / w))
        if not (0 <= x < d.shape[1] and 0 <= y < d.shape[0] and abs(z[y, x] - level) < 0.002):
            continue
        # A raised part or table must have some visible lower surroundings.
        x0, y0, x1, y1 = bbox
        pad = max(4, min(x1 - x0, y1 - y0) // 3)
        around = z[max(0, y0 - pad) : y1 + pad, max(0, x0 - pad) : x1 + pad]
        if kind != "hint" and np.count_nonzero(around < level - 0.005) < 0.02 * around.size:
            continue
        found.append(Candidate((x, y), (float(center[0]), float(center[1]), level), bbox, float(radius), float(score)))
    return sorted(found, key=lambda item: -item.confidence)[:limit]


def side_hint(rgb, depth, K, T_world_cv):
    """A visible wood patch for exploration only. It need not have clearance for placement."""
    hints = detect(rgb, depth, K, T_world_cv, kind="hint", limit=1)
    return hints[0] if hints else None


def annotate(rgb, candidates):
    """Number the proposals from one in the order passed to the model."""
    image = rgb.copy()
    h, w = image.shape[:2]
    for number, candidate in enumerate(candidates, 1):
        x0, y0, x1, y1 = candidate.bbox
        color = (255, 220, 25)
        cv2.rectangle(image, (x0, y0), (x1 - 1, y1 - 1), color, 2)
        cv2.drawMarker(image, candidate.pixel, color, cv2.MARKER_CROSS, 9, 1)
        x = max(11, min(w - 12, (x0 + x1) // 2))
        y = y0 - 13 if y0 >= 25 else min(h - 12, y1 + 13)
        cv2.circle(image, (x, y), 11, color, -1)
        cv2.putText(image, str(number), (x - 6, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0), 2, cv2.LINE_AA)
    return image
