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

from robolloon import kinematics as kin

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
    jump_limit: float = 250.0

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
            if float(np.linalg.norm(residual)) > self.jump_limit:
                # Different balloon far away: snap. Without this the alpha-beta
                # filter crawls across the image and never re-converges.
                self.position = measurement.copy()
                self.velocity = np.zeros(2)
            else:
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


@dataclass
class WorldTracker:
    """Constant-velocity alpha-beta filter on a fused 3D point.

    Same gains as the pixel ``Tracker`` but in world space (metres), because
    the aim and the pointing gate work on the fused point. ``predict(lead_s)``
    extrapolates the filtered position by ``velocity * lead_s`` so the beam
    is compared with where the balloon will be when it is evaluated, one
    control step (plus processing latency on hardware) after the frame was
    read. A residual beyond ``jump_limit_m`` snaps to the measurement with
    zero velocity (different balloon / lock change); speed is clamped so a
    stale estimate cannot throw the aim.
    """

    alpha: float = 0.5
    beta: float = 0.15
    jump_limit_m: float = 0.25
    max_speed_mps: float = 3.0

    def __post_init__(self) -> None:
        self.position: np.ndarray | None = None
        self.velocity = np.zeros(3)
        self.updates = 0

    @classmethod
    def from_config(cls, cfg) -> "WorldTracker":
        return cls(cfg.tracking.alpha, cfg.tracking.beta)

    def reset(self) -> None:
        self.position = None
        self.velocity = np.zeros(3)
        self.updates = 0

    @property
    def alive(self) -> bool:
        return self.position is not None

    @property
    def speed_mps(self) -> float:
        return float(np.linalg.norm(self.velocity))

    def _clamp_speed(self) -> None:
        speed = float(np.linalg.norm(self.velocity))
        if speed > self.max_speed_mps and speed > 0.0:
            self.velocity = self.velocity * (self.max_speed_mps / speed)

    def update(self, point, dt: float) -> np.ndarray:
        dt = max(float(dt), 1e-6)
        measurement = np.asarray(point, dtype=float).reshape(3)
        if self.position is None:
            self.position = measurement.copy()
            self.velocity = np.zeros(3)
        else:
            predicted = self.position + self.velocity * dt
            residual = measurement - predicted
            if float(np.linalg.norm(residual)) > self.jump_limit_m:
                self.position = measurement.copy()
                self.velocity = np.zeros(3)
            else:
                self.position = predicted + self.alpha * residual
                self.velocity = self.velocity + (self.beta * residual) / dt
                self._clamp_speed()
        self.updates += 1
        return self.position.copy()

    def predict(self, lead_s: float) -> np.ndarray | None:
        if self.position is None:
            return None
        return self.position + self.velocity * float(lead_s)

    def adopt(self, other: "WorldTracker") -> None:
        """Copy another world tracker's state (pop handover from shadow)."""
        if other is None or other.position is None:
            self.reset()
            return
        self.position = other.position.copy()
        self.velocity = other.velocity.copy()
        self.updates = other.updates


def select_target(detections, prediction: np.ndarray | None, locked_target=None, max_jump: float = 150.0):
    """Keeps the current balloon while it remains the nearest one.

    When a locked pixel target is given, return the nearest detection to it
    only if it is within ``max_jump`` pixels; otherwise return None so the
    caller coasts on the prediction instead of hopping to another balloon.
    """
    if not detections:
        return None
    anchor = locked_target if locked_target is not None else prediction
    if anchor is not None:
        distances = [np.hypot(d.u - anchor[0], d.v - anchor[1]) for d in detections]
        index = int(np.argmin(distances))
        if distances[index] <= max_jump:
            return detections[index]
        return None
    return max(detections, key=lambda d: d.area)


class LockID:
    """Sticky balloon identity for the tool-mounted (TCP) camera.

    Fairness rule: identity comes only from detections. The first balloon
    seen while searching becomes the lock. Identity is anchored in **world
    coordinates** (each detection projected through its camera ray to a 3D
    point), because TCP pixels swing every aim step and pixel anchoring
    oscillates between balloons. While locked, only that balloon is fed to
    the tracker/estimator; other detections are ignored. The lock releases
    only on pop, on tracker coast expiry, or when no detection is near the
    locked world point for ``miss_limit`` consecutive frames. Fixed cameras
    do not use this class, so their behaviour is unchanged.
    """

    def __init__(self, max_jump: float = 250.0, miss_limit: int = 30, world_jump_m: float = 0.18):
        self.max_jump = float(max_jump)
        self.miss_limit = int(miss_limit)
        self.world_jump_m = float(world_jump_m)
        self.active = False
        self.anchor = None
        self.world_point = None
        self.misses = 0

    def reset(self) -> None:
        self.active = False
        self.anchor = None
        self.world_point = None
        self.misses = 0

    def _world(self, detection, rig, geo, q, cfg, view):
        # Fused 3D point (radius/depth range), not the plane intersection:
        # plane error at TCP angles exceeds the identity gate.
        obs = None
        try:
            from robolloon import cameras as cam_module

            obs = cam_module.Observation.from_detection(view, detection)
            fused = cam_module.estimate_target(obs, {view: [obs]}, rig, geo, q, cfg, cfg.sim.balloon_radius)
            if fused is not None:
                return np.asarray(fused.point, dtype=float)
        except Exception:
            pass
        ray = rig.ray(view, float(detection.u), float(detection.v), q, geo)
        hit = kin.intersect_plane(ray[0], ray[1], cfg.fusion.plane_x)
        if hit is None:
            return None
        return hit[1]

    def filter(self, detections, prediction, rig=None, geo=None, q=None, cfg=None, view=None):
        """Return [chosen] or []. Acquires on first sight, sticks after."""
        if not detections:
            if self.active:
                self.misses += 1
                if self.misses >= self.miss_limit:
                    self.reset()
            return []
        use_world = rig is not None and geo is not None and q is not None and cfg is not None and view is not None
        if use_world:
            worlds = [self._world(d, rig, geo, q, cfg, view) for d in detections]
            if not self.active:
                centre = np.array([320.0, 240.0])
                near = [d for d in detections if np.hypot(d.u - centre[0], d.v - centre[1]) <= 160.0]
                pool_idx = [i for i, d in enumerate(detections) if d in near] if near else list(range(len(detections)))
                best_i = max(pool_idx, key=lambda i: detections[i].area)
                chosen = detections[best_i]
                self.active = True
                self.world_point = worlds[best_i].copy() if worlds[best_i] is not None else None
                self.anchor = np.array([float(chosen.u), float(chosen.v)], dtype=float)
                self.misses = 0
                return [chosen]
            if self.world_point is not None:
                dists = [float(np.linalg.norm(w - self.world_point)) if w is not None else float("inf") for w in worlds]
                index = int(np.argmin(dists))
                if dists[index] <= self.world_jump_m:
                    self.misses = 0
                    self.world_point = worlds[index].copy()
                    self.anchor = np.array([float(detections[index].u), float(detections[index].v)], dtype=float)
                    return [detections[index]]
                # Locked balloon not reliably re-detected this frame (merged
                # blobs / radius jitter). Keep the coasted tracker target
                # instead of feeding a wrong-balloon detection: the caller
                # aims at the prediction, which is the honest TCP behaviour.
                self.misses += 1
                if self.misses >= self.miss_limit:
                    self.reset()
                return []
            # Fall through to pixel anchoring when world point unavailable.
        if not self.active:
            centre = np.array([320.0, 240.0])
            near = [d for d in detections if np.hypot(d.u - centre[0], d.v - centre[1]) <= 160.0]
            pool = near if near else detections
            chosen = max(pool, key=lambda d: d.area)
            self.active = True
            self.anchor = np.array([float(chosen.u), float(chosen.v)], dtype=float)
            self.misses = 0
            return [chosen]
        anchor = prediction if prediction is not None else self.anchor
        if anchor is None:
            anchor = self.anchor
        distances = [float(np.hypot(d.u - anchor[0], d.v - anchor[1])) for d in detections]
        index = int(np.argmin(distances))
        if distances[index] <= self.max_jump:
            self.misses = 0
            self.anchor = np.array([float(detections[index].u), float(detections[index].v)], dtype=float)
            return [detections[index]]
        self.misses += 1
        if self.misses >= self.miss_limit:
            self.reset()
        return []

    def release(self) -> None:
        self.reset()


class ScanPolicy:
    """Raster search used only by a tool-mounted camera.

    Fixed views see the whole workspace and never scan, which is exactly one of
    the costs the camera study measures. The order starts at centre and moves
    outward, and each waypoint is held briefly so detection can lock.
    """

    def __init__(self, pan_limit: float, pitch_limit: float, step_deg: float = 20.0):
        step = np.deg2rad(step_deg)
        yaw_values = np.arange(-pan_limit, pan_limit + 1e-9, step)
        pitch_values = [0.0, np.deg2rad(10.0), np.deg2rad(-10.0), np.deg2rad(20.0), np.deg2rad(-20.0)]
        pts = [
            (float(yaw), float(np.clip(pitch, -pitch_limit, pitch_limit)))
            for pitch in pitch_values
            for yaw in yaw_values
        ]
        pts.sort(key=lambda p: (abs(p[1]), abs(p[0])))
        self.waypoints = pts
        self.index = 0
        self.settle = 0.0

    def next(self) -> tuple[float, float]:
        waypoint = self.waypoints[self.index % len(self.waypoints)]
        self.index += 1
        return waypoint

    def reset(self) -> None:
        self.index = 0
