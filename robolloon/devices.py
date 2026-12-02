"""Device protocols and offline fakes.

The pipeline talks to four interfaces only. Webots, MuJoCo, a video file and
the synthetic scene all implement them, so the loop never learns which backend
is running.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class FrameSource(Protocol):
    def read(self, view: str = "external") -> np.ndarray:
        ...

    def close(self) -> None:
        ...


class Gimbal(Protocol):
    def command(self, yaw: float, pitch: float) -> None:
        ...

    def state(self) -> tuple[float, float]:
        ...


class AlertSink(Protocol):
    def set(self, locked: bool, armed: bool) -> None:
        ...


class GroundTruthSource(Protocol):
    def boxes(self, view: str = "external") -> list:
        ...

    def shot_hit(self, origin, direction) -> str | None:
        ...

    def balloon_pose(self, balloon_id: int):
        ...


class FakeFrameSource:
    """Returns a stored frame, or a copy of one frame for every view."""

    def __init__(self, frame: np.ndarray | None = None, width: int = 640, height: int = 480):
        self.frames: dict[str, np.ndarray] = {}
        self.default = (
            np.zeros((height, width, 3), dtype=np.uint8)
            if frame is None
            else np.asarray(frame, dtype=np.uint8).copy()
        )

    def set(self, view: str, frame: np.ndarray) -> None:
        self.frames[view] = np.asarray(frame, dtype=np.uint8).copy()

    def read(self, view: str = "external") -> np.ndarray:
        return self.frames.get(view, self.default).copy()

    def close(self) -> None:
        return None


class FakeGimbal:
    """Instantaneous gimbal, useful for unit tests."""

    def __init__(self, initial: tuple[float, float] = (0.0, 0.0)):
        self.angles = (float(initial[0]), float(initial[1]))

    def command(self, yaw: float, pitch: float) -> None:
        self.angles = (float(yaw), float(pitch))

    def state(self) -> tuple[float, float]:
        return self.angles


class SimulatedGimbal:
    """First-order servo with a rate limit and a deadband.

    This is the actuator model used by the synthetic and Webots loops. Backlash
    and transport delay live in ``04_impairments`` because they are easier to
    test there.
    """

    def __init__(self, initial: tuple[float, float] = (0.0, 0.0),
                 max_rate: float = np.deg2rad(60.0), tau: float = 0.05,
                 deadband: float = np.deg2rad(0.1)):
        self.angles = np.array(initial, dtype=float)
        self.target = self.angles.copy()
        self.max_rate = float(max_rate)
        self.tau = max(float(tau), 1e-6)
        self.deadband = float(deadband)

    def command(self, yaw: float, pitch: float) -> None:
        self.target = np.array([float(yaw), float(pitch)])

    def step(self, dt: float) -> None:
        error = self.target - self.angles
        error[np.abs(error) < self.deadband] = 0.0
        rate = np.clip(error / self.tau, -self.max_rate, self.max_rate)
        self.angles = self.angles + rate * float(dt)

    def state(self) -> tuple[float, float]:
        return float(self.angles[0]), float(self.angles[1])


class FakeAlertSink:
    def __init__(self):
        self.last = (False, False)
        self.history: list[tuple[bool, bool]] = []

    def set(self, locked: bool, armed: bool) -> None:
        self.last = (bool(locked), bool(armed))
        self.history.append(self.last)


class FakeGroundTruth:
    def __init__(self, boxes: list | None = None, hit: str | None = None):
        self._boxes = boxes or []
        self._hit = hit

    def boxes(self, view: str = "external") -> list:
        return list(self._boxes)

    def shot_hit(self, origin, direction) -> str | None:
        return self._hit

    def balloon_pose(self, balloon_id: int):
        for box in self._boxes:
            if box.get("id") == balloon_id:
                return box.get("center")
        return None
