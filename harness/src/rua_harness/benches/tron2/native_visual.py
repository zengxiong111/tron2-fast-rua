"""Independent RGB-D observation of a raised, circular metal top. No motion policy."""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from .native_vision import _geometry, _planes


@dataclass(frozen=True)
class MetalTop:
    """Pixel in the original rectified image, and centre in the supplied Z-up world."""

    camera: str
    pixel: tuple[int, int]
    world: tuple[float, float, float]
    confidence: float  # relative evidence, not a probability


def _circle(points):
    """Fit metric arcs. A partial view can truncate the silhouette with a straight chord."""
    hull = cv2.convexHull(points.astype(np.float32))[:, 0].astype(float)
    if len(hull) < 7:
        return None
    # The diameter prior is the same broad part-size range used in native_vision.
    # Estimate from subsets of the boundary so a finger does not set the radius.
    i = np.arange(len(hull))
    a = hull
    b = hull[(i + len(i) // 3) % len(i)] - a
    c = hull[(i + 2 * len(i) // 3) % len(i)] - a
    det = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
    keep = abs(det) > 1e-8
    if not keep.any():
        return None
    numerator = (b * b).sum(1)[:, None] * c - (c * c).sum(1)[:, None] * b
    centers = a[keep] + numerator[keep, ::-1] * [1, -1] / (2 * det[keep, None])
    dist = np.linalg.norm(hull[None] - centers[:, None], axis=2)
    radii = np.median(dist, axis=1)
    err = np.abs(dist / radii[:, None] - 1)
    best = np.argmin(np.minimum(err, 0.15).mean(axis=1))
    radius = radii[best]
    good = err[best] < 0.09
    if not 0.0225 <= radius <= 0.055 or good.mean() < 0.65:
        return None
    # Least-squares refinement on the visible arc, centred to avoid cancellation.
    xy = hull[good] - centers[best]
    fit = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))], (xy * xy).sum(1), rcond=None)[0]
    center = centers[best] + fit[:2]
    return center, float(np.median(np.linalg.norm(hull[good] - center, axis=1)))


def _view(name, rgb, depth, k, transform):
    d, rays, origin = _geometry(depth, k, transform)
    if rgb.dtype != np.uint8 or rgb.shape != (*d.shape, 3):
        raise ValueError("expected aligned RGB-D frames")
    v, u = np.indices(d.shape)
    directions = np.stack((u, v, np.ones_like(u)), -1) @ rays.T
    cloud = origin + directions * np.where(np.isfinite(d) & (d > 0), d, np.nan)[..., None]
    z = cloud[..., 2]
    camera = np.linalg.inv(rays)
    theta = np.arange(40) * (2 * np.pi / 40)
    rings = np.outer([0, 0.3, 0.62, 0.87, 1.25, 1.55], np.exp(1j * theta))
    offsets = np.stack([rings.real, rings.imag, np.zeros_like(rings.real)], axis=-1)
    for box, mask, _ in _planes(z):
        points = cloud[box][mask]
        level = float(np.median(points[:, 2]))
        extent = np.ptp(points[:, :2], axis=0)
        if level >= origin[2] or max(extent) > 0.15 or min(extent) < 0.025:
            continue
        fit = _circle(points[:, :2])
        if fit is None:
            continue
        center, radius = fit
        world = (float(center[0]), float(center[1]), level)
        projected = (world + offsets * radius - origin) @ camera.T
        if projected[..., 2].min() <= 0:
            continue
        x, y = np.rint(projected[..., :2] / projected[..., 2:]).astype(int).transpose(2, 0, 1)
        inside = (x >= 0) & (x < d.shape[1]) & (y >= 0) & (y < d.shape[0])
        delta = np.full_like(x, np.nan, dtype=float)
        delta[inside] = z[y[inside], x[inside]] - level
        on = np.abs(delta) < 0.0025
        # A collar has a lower centre. A shelf has no drop around the rim.
        # Missing depth is never counted as a height drop or surface support.
        fill, rim = on[1:3].mean(), on[3].mean()
        lower = (delta[4:] < -0.005).mean()
        # Foreground fingers can hide part of a solid top. A hole instead
        # exposes a *lower* surface, which must not earn this allowance.
        foreground = (delta[1:3] > 0.005).mean()
        if (
            not on[0, 0]
            or fill < max(0.65, 0.75 - 0.5 * foreground)
            or rim < 0.55
            or lower < 0.18
            or on[4:].mean() > 0.35
        ):
            continue
        colors = rgb[box][mask].astype(float)
        neutral = 1 - np.median(np.ptp(colors, axis=1) / np.maximum(32, colors.max(axis=1)))
        if neutral < 0.55:
            continue
        score = 0.35 * fill + 0.25 * rim + 0.2 * neutral + 0.2 * lower
        yield MetalTop(name, (int(x[0, 0]), int(y[0, 0])), world, float(score)), radius


def find_metal_top(frames):
    """Rank unmarked Bridge.capture views. Abstain if two distinct tops look equally plausible."""
    candidates = [(top, r) for name, frame in frames.items() for top, r in _view(name, *frame)]
    ranked = []
    for top, radius in candidates:
        views = {
            other.camera
            for other, r in candidates
            if np.linalg.norm(np.subtract(other.world, top.world)) < 0.3 * min(radius, r)
        }
        score = top.confidence * (1.0 if len(views) > 1 else 0.82)
        ranked.append((replace(top, confidence=score), radius))
    if not ranked:
        return None
    best, radius = max(ranked, key=lambda pair: pair[0].confidence)
    for other, r in ranked:
        if np.linalg.norm(np.subtract(other.world, best.world)) > min(radius, r):
            if best.confidence - other.confidence < 0.06:
                return None
    return best
