"""Laser geometry, virtual spot detection, pointing error and pop dwell.

The beam is virtual in Stage 1. It is still modelled honestly: the ray starts
at the tip, hits a sphere or the backdrop, the hit point is projected into every
camera that can see it, and the spot has to be detected back from the image
before a hit is confirmed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from robolloon import kinematics as kin
from robolloon import scene as scene_module


@dataclass(frozen=True)
class Spot:
    u: float
    v: float
    area: float
    score: float = 1.0


def detect_spot(frame: np.ndarray, roi: tuple[int, int, int, int] | None = None,
                min_area: float = 4.0) -> Spot | None:
    """Find the white-hot laser core.

    The balloon highlight is deliberately light red and saturated, so a
    low-saturation, very bright blob is the spot and nothing else. In the TCP
    view the spot sits on the balloon surface, where it merges with the red
    mask used for detection; the brightest low-saturation core inside the
    balloon contour is therefore searched first, then the whole ROI.
    """
    if frame is None or frame.size == 0:
        return None
    x0 = y0 = 0
    region = frame
    if roi is not None:
        x0, y0, x1, y1 = roi
        region = frame[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
        if region.size == 0:
            return None
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 235), (179, 60, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: Spot | None = None
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            continue
        u = moments["m10"] / moments["m00"] + x0
        v = moments["m01"] / moments["m00"] + y0
        candidate = Spot(float(u), float(v), area, min(1.0, area / 30.0))
        if best is None or candidate.area > best.area:
            best = candidate
    if best is not None:
        return best
    # Fallback: brightest low-saturation pixel cluster. Catches the merged
    # spot-on-balloon case where white core touches the red contour.
    sat = hsv[:, :, 1].astype(np.int16)
    val = hsv[:, :, 2]
    core = (sat < 90) & (val >= 200)
    if not np.any(core):
        return None
    ys, xs = np.nonzero(core)
    weights = val[ys, xs].astype(float)
    u = float(np.average(xs, weights=weights)) + x0
    v = float(np.average(ys, weights=weights)) + y0
    return Spot(u, v, float(len(xs)), min(1.0, len(xs) / 30.0))


def beam(q: Sequence[float], geo: kin.Geometry) -> tuple[np.ndarray, np.ndarray]:
    return kin.forward(q, geo)


def shot(scene: scene_module.Scene, q: Sequence[float], geo: kin.Geometry) -> scene_module.Shot:
    origin, direction = beam(q, geo)
    return scene_module.scene_hit(scene, origin, direction)


def pointing_error_deg(target: Sequence[float], q: Sequence[float], geo: kin.Geometry) -> float:
    origin, direction = beam(q, geo)
    wanted = np.asarray(target, dtype=float) - origin
    if np.linalg.norm(wanted) < 1e-9:
        return 0.0
    return float(np.rad2deg(kin.angular_error(direction, wanted)))


def spot_offset(spot: Spot | None, box: dict | None) -> tuple[float, float]:
    if spot is None or box is None:
        return (float("nan"), float("nan"))
    return (spot.u - float(box["u"]), spot.v - float(box["v"]))


class SpotCorrector:
    """Bounded proportional-integral pixel error to target pixel rate."""

    def __init__(self, kp: float = 4.0, ki: float = 0.5, limit: float = 400.0):
        self.kp = float(kp)
        self.ki = float(ki)
        self.limit = float(limit)
        self.integral = np.zeros(2)

    def reset(self) -> None:
        self.integral = np.zeros(2)

    def update(self, error: Sequence[float], dt: float) -> np.ndarray:
        error = np.asarray(error, dtype=float)
        if not np.all(np.isfinite(error)):
            return np.zeros(2)
        self.integral += error * max(float(dt), 0.0)
        self.integral = np.clip(self.integral, -self.limit, self.limit)
        rate = self.kp * error + self.ki * self.integral
        norm = float(np.linalg.norm(rate))
        if norm > self.limit:
            rate *= self.limit / norm
        return rate


class PopTracker:
    """Accumulates on-target time per balloon and reports a pop once."""

    def __init__(self, dwell_s: float = 0.5):
        self.dwell_s = float(dwell_s)
        self.balloon_id: int | None = None
        self.elapsed = 0.0

    def reset(self) -> None:
        self.balloon_id = None
        self.elapsed = 0.0

    def update(self, balloon_id: int | None, on_target: bool, dt: float) -> bool:
        if not on_target or balloon_id is None:
            self.reset()
            return False
        if balloon_id != self.balloon_id:
            self.balloon_id = int(balloon_id)
            self.elapsed = 0.0
        self.elapsed += max(float(dt), 0.0)
        if self.elapsed >= self.dwell_s:
            self.reset()
            return True
        return False
