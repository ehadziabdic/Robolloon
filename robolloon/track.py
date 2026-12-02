"""Temporal stability, alpha-beta tracking, target selection and search.

The filter is deliberately simple and testable: an N-of-M confirmation with
hysteresis, and a constant-velocity alpha-beta tracker. A Kalman filter is only
justified if the measured jitter says so, and that decision belongs in the
report, not in the code by default.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

SEARCHING = "SEARCHING"
TRACKING = "TRACKING"
LOCKED = "LOCKED"


class Stabiliser:
    def __init__(self, window: int = 10, enter: int = 5, exit: int = 3,
                 conf_enter: float = 0.55, conf_stay: float = 0.35):
        self.window = int(window)
        self.enter = int(enter)
        self.exit = int(exit)
        self.conf_enter = float(conf_enter)
        self.conf_stay = float(conf_stay)
        self.hits: deque[int] = deque(maxlen=self.window)
        self.locked = False
        self.transitions: list[str] = []

    @classmethod
    def from_config(cls, cfg) -> "Stabiliser":
        return cls(cfg.tracking.window, cfg.tracking.enter, cfg.tracking.exit,
                   cfg.detector.conf_enter, cfg.detector.conf_stay)

    def reset(self) -> None:
        self.hits.clear()
        self.locked = False
        self.transitions.clear()

    def update(self, detections, dt: float = 0.0) -> str:
        threshold = self.conf_stay if self.locked else self.conf_enter
        strong = [d for d in detections if float(getattr(d, "conf", 1.0)) >= threshold]
        self.hits.append(1 if strong else 0)
        total = int(sum(self.hits))
        previous = self.locked
        if not self.locked and total >= self.enter and len(self.hits) >= min(self.enter, self.window):
            self.locked = True
        elif self.locked and total <= self.exit:
            self.locked = False
        if self.locked != previous:
            self.transitions.append(LOCKED if self.locked else TRACKING)
        if self.locked:
            return LOCKED
        return TRACKING if strong else SEARCHING


@dataclass
class Tracker:
    alpha: float = 0.5
    beta: float = 0.15
    max_coast: int = 5

    def __post_init__(self) -> None:
        self.position: np.ndarray | None = None
        self.velocity = np.zeros(2)
        self.coast = 0
        self.updates = 0

    @classmethod
    def from_config(cls, cfg) -> "Tracker":
        return cls(cfg.tracking.alpha, cfg.tracking.beta, cfg.tracking.max_coast)

    def reset(self) -> None:
        self.position = None
        self.velocity = np.zeros(2)
        self.coast = 0
        self.updates = 0

    def predict(self, dt: float) -> np.ndarray | None:
        if self.position is None:
            return None
        return self.position + self.velocity * float(dt)

    @property
    def velocity_px_s(self) -> np.ndarray:
        return self.velocity.copy()

    def update(self, u: float, v: float, dt: float) -> np.ndarray:
        dt = max(float(dt), 1e-6)
        measurement = np.array([float(u), float(v)])
        if self.position is None:
            self.position = measurement.copy()
            self.velocity = np.zeros(2)
        else:
            predicted = self.position + self.velocity * dt
            residual = measurement - predicted
            self.position = predicted + self.alpha * residual
            self.velocity = self.velocity + (self.beta * residual) / dt
        self.coast = 0
        self.updates += 1
        return self.position.copy()

    def miss(self, dt: float) -> np.ndarray | None:
        if self.position is None:
            return None
        self.coast += 1
        if self.coast > self.max_coast:
            self.reset()
            return None
        self.position = self.position + self.velocity * float(dt)
        return self.position.copy()

    @property
    def alive(self) -> bool:
        return self.position is not None


def select_target(detections, prediction: np.ndarray | None, max_jump: float = 150.0):
    """Keeps the current balloon while it remains the nearest one."""
    if not detections:
        return None
    if prediction is not None:
        distances = [np.hypot(d.u - prediction[0], d.v - prediction[1]) for d in detections]
        index = int(np.argmin(distances))
        if distances[index] <= max_jump:
            return detections[index]
    return max(detections, key=lambda d: d.area)


class ScanPolicy:
    """Raster search used only by a tool-mounted camera.

    Fixed views see the whole workspace and never scan, which is exactly one of
    the costs the camera study measures.
    """

    def __init__(self, pan_limit: float, pitch_limit: float, step_deg: float = 25.0):
        step = np.deg2rad(step_deg)
        yaw_values = np.arange(-pan_limit, pan_limit + 1e-9, step)
        pitch_values = [0.0, np.deg2rad(10.0), np.deg2rad(-10.0)]
        self.waypoints = [
            (float(yaw), float(np.clip(pitch, -pitch_limit, pitch_limit)))
            for pitch in pitch_values
            for yaw in yaw_values
        ]
        self.index = 0
        self.settle = 0.0

    def next(self) -> tuple[float, float]:
        waypoint = self.waypoints[self.index % len(self.waypoints)]
        self.index += 1
        return waypoint

    def reset(self) -> None:
        self.index = 0
