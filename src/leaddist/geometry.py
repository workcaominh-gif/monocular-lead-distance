"""Monocular distance geometry, ported from the Gap Cat iOS app (Swift) to Python.

Conventions: image pixels with the origin at the top-left; `horizon` is the image row
of the horizon as a fraction of the image height (0.5 = middle); distances in metres,
measured forward along the road (z), not along the optical axis.

Two estimates, as in the app:
  * ground plane: the bottom edge of the box is where the wheels touch a flat road,
    seen by a camera `height` metres above it, so the row below the horizon gives depth;
  * size prior: focal x typical real height / box height in pixels.
The app uses the ground estimate under 25 m, the size estimate beyond 40 m, and a
linear blend in between (`blended_distance`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

# BDD100K class ids used by the detector: 0 person, 1 rider, 2 car, 3 truck, 4 bus,
# 5 train, 6 motorbike, 7 bicycle (8 traffic light and 9 traffic sign are not road users).
# Typical real heights in metres (the size prior of the app).
TYPICAL_HEIGHT = {0: 1.65, 1: 1.45, 2: 1.5, 3: 3.0, 4: 3.2, 5: 3.8, 6: 1.1, 7: 1.0}

MIN_DENOMINATOR = 0.015      # horizon is ill-conditioned below this
Z_RANGE = (0.5, 80.0)        # metres, ground points outside are rejected
MAX_LATERAL = 30.0           # metres
WHEELS_FULL_UNDER = 25.0     # ground-plane distance used alone under this
WHEELS_NONE_OVER = 40.0      # ... and not at all beyond this


@dataclass(frozen=True)
class CameraModel:
    """Pinhole camera over a flat road.

    width, height_px  image size in pixels
    focal             focal length in pixels
    horizon           horizon row / image height
    height            camera height above the road, metres
    """
    width: float
    height_px: float
    focal: float
    horizon: float = 0.5
    height: float = 1.4

    @property
    def pitch(self) -> float:
        """Camera pitch in radians (positive: looking down)."""
        return pitch_from_horizon(self.horizon, self.height_px, self.focal)


def pitch_from_horizon(horizon: float, height_px: float, focal: float) -> float:
    """Pitch (rad, positive looks down) of a camera whose horizon is at row horizon*height_px."""
    return math.atan((height_px / 2.0 - horizon * height_px) / focal)


def horizon_from_pitch(pitch: float, height_px: float, focal: float) -> float:
    """Inverse of `pitch_from_horizon`."""
    return (height_px / 2.0 - focal * math.tan(pitch)) / height_px


def ground_point(cam: CameraModel, x_px: float, y_px: float) -> Optional[tuple[float, float]]:
    """(x right, z forward) in metres of the road point seen at pixel (x_px, y_px), or None."""
    if not (cam.focal > 0 and cam.height > 0 and cam.width > 0 and cam.height_px > 0):
        return None
    rx = (x_px - cam.width / 2.0) / cam.focal
    ry = (y_px - cam.height_px / 2.0) / cam.focal
    p = cam.pitch
    denominator = math.sin(p) + ry * math.cos(p)
    if denominator <= MIN_DENOMINATOR:
        return None
    depth = cam.height / denominator
    x = rx * depth
    z = depth * (math.cos(p) - ry * math.sin(p))
    if not (math.isfinite(x) and math.isfinite(z)):
        return None
    if z < Z_RANGE[0] or z > Z_RANGE[1] or abs(x) > MAX_LATERAL:
        return None
    return x, z


def ground_distance(cam: CameraModel, box: Sequence[float]) -> Optional[float]:
    """Forward distance to the middle of the box's bottom edge, box = (x1, y1, x2, y2) px.

    None when the bottom edge is cut by the picture bottom (under 97% of the height,
    where the bonnet is), at or above the horizon, or out of range.
    """
    x1, _, x2, y2 = box
    if y2 >= 0.97 * cam.height_px:
        return None
    pt = ground_point(cam, (x1 + x2) / 2.0, y2)
    return None if pt is None else pt[1]


def size_distance(cam: CameraModel, box: Sequence[float], real_height: float) -> Optional[float]:
    """focal x real height / box height (pixels)."""
    h = box[3] - box[1]
    if h <= 1:
        return None
    return cam.focal * real_height / h


def blended_distance(ground: Optional[float], size: float) -> tuple[float, float]:
    """The app's blend: ground plane under 25 m, size prior beyond 40 m, linear between.

    Returns (distance, weight of the ground estimate).
    """
    if ground is None:
        return size, 0.0
    w = min(1.0, max(0.0, (WHEELS_NONE_OVER - ground) / (WHEELS_NONE_OVER - WHEELS_FULL_UNDER)))
    return w * ground + (1.0 - w) * size, w


def wheels_hidden(box: Sequence[float], others: Sequence[Sequence[float]]) -> bool:
    """True when nearer boxes (reaching lower in the picture) cover 60% or more of this box's width."""
    x1, y1, x2, y2 = box
    spans = []
    for o in others:
        if tuple(o) == tuple(box):
            continue
        if o[3] > y2 + 4 and o[1] < y2:
            a, b = max(o[0], x1), min(o[2], x2)
            if a < b:
                spans.append((a, b))
    spans.sort()
    hidden, reached = 0.0, x1
    for a, b in spans:
        if b > reached:
            hidden += b - max(a, reached)
            reached = b
    return hidden >= 0.6 * (x2 - x1)


def _median(v):
    s = sorted(v)
    return s[len(s) // 2]


def fit_horizon(samples: Sequence[tuple[float, float]], camera_height: float, frame_height: float):
    """Horizon (and camera height) from road users, after Hoiem, Efros and Hebert (2006).

    samples: (scale, bottom_row) per detection, where scale = box height in px divided by the
    real height in metres (px/m; the app divides by 1.5 for cars and 1.0 for motorbikes) and
    bottom_row = the wheels row in px. On flat ground bottom = horizon_row + camera_height x scale,
    so a line fitted through the samples starts at the horizon row and has the camera height as slope.
    With too little spread in scale (max/min < 2.5) the slope is not fitted: `camera_height` is kept
    and only the horizon is found. Outliers are dropped twice.

    Returns (horizon fraction, fitted camera height or None) or None when fewer than 12 samples
    agree to within 2% of the picture or the result is implausible. The same acceptance rules as the app.
    """
    if len(samples) < 12 or frame_height <= 0:
        return None
    points = [(s, b) for s, b in samples]
    xs = [p[0] for p in points]
    spread = max(xs) / max(1e-6, min(xs)) >= 2.5
    a, b = 0.0, camera_height
    for pass_ in range(3):
        if spread:
            n = len(points)
            mx = sum(p[0] for p in points) / n
            my = sum(p[1] for p in points) / n
            sxx = sum((p[0] - mx) ** 2 for p in points)
            sxy = sum((p[0] - mx) * (p[1] - my) for p in points)
            if sxx <= 0:
                return None
            b = sxy / sxx
            a = my - b * mx
        else:
            a = _median([p[1] - camera_height * p[0] for p in points])
        residuals = [abs(p[1] - a - b * p[0]) for p in points]
        limit = max(3 * 1.48 * _median(residuals), 0.005 * frame_height)
        if pass_ < 2:
            points = [p for p in points if abs(p[1] - a - b * p[0]) <= limit]
            if len(points) < 10:
                return None
    typical = _median([abs(p[1] - a - b * p[0]) for p in points])
    horizon = a / frame_height
    if not (typical < 0.02 * frame_height and 0.25 <= horizon <= 0.75):
        return None
    if spread and not (0.8 <= b <= 2.4):
        return None
    return horizon, (b if spread else None)
