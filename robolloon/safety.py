"""Laser safety: a pure interlock, an arming timer and a watchdog.

Safety is a function, not a code path. Every condition returns a named reason,
so a log can explain why the laser was off. The physical Stage 2 build adds a
hardware switch in series with the laser pin and a watchdog in the firmware;
this module is the host-side half of the same policy.
"""

from __future__ import annotations

import time

import numpy as np

from robolloon import kinematics as kin

REASONS = (
    "no_stable_target",
    "outside_safe_cone",
    "pointing_error_too_high",
    "hardware_switch_off",
    "serial_link_dead",
)


def should_arm(stable: bool, in_cone: bool, error_ok: bool, switch_on: bool,
               link_alive: bool) -> tuple[bool, str]:
    conditions = (stable, in_cone, error_ok, switch_on, link_alive)
    for satisfied, reason in zip(conditions, REASONS):
        if not satisfied:
            return False, reason
    return True, "ok"


def inside_safe_cone(direction, cone_deg: float, axis=(1.0, 0.0, 0.0)) -> bool:
    angle = kin.angular_error(direction, axis)
    return bool(angle <= np.deg2rad(float(cone_deg)))


class Watchdog:
    def __init__(self, timeout_ms: float = 500.0, clock=time.monotonic):
        self.timeout = float(timeout_ms) / 1000.0
        self.clock = clock
        self.last: float | None = None

    def tick(self, now: float | None = None) -> None:
        self.last = self.clock() if now is None else float(now)

    def alive(self, now: float | None = None) -> bool:
        if self.last is None:
            return False
        current = self.clock() if now is None else float(now)
        return (current - self.last) <= self.timeout


class ArmingTimer:
    def __init__(self, arming_s: float = 0.7):
        self.arming_s = float(arming_s)
        self.elapsed = 0.0

    def reset(self) -> None:
        self.elapsed = 0.0

    def update(self, conditions_ok: bool, dt: float) -> bool:
        if not conditions_ok:
            self.elapsed = 0.0
            return False
        self.elapsed += max(float(dt), 0.0)
        return self.elapsed >= self.arming_s


class SafetyGate:
    """Combines the five conditions with the arming dwell."""

    def __init__(self, cfg, clock=time.monotonic):
        self.cfg = cfg
        self.timer = ArmingTimer(cfg.safety.arming_ms / 1000.0)
        self.clock = clock
        self.armed = False
        self.last_reason = "no_stable_target"

    def reset(self) -> None:
        self.timer.reset()
        self.armed = False
        self.last_reason = "no_stable_target"

    def update(self, stable: bool, direction, error_deg: float, switch_on: bool,
               link_alive: bool, dt: float) -> tuple[bool, str]:
        in_cone = inside_safe_cone(direction, self.cfg.safety.safe_cone_deg)
        error_ok = bool(np.isfinite(error_deg) and error_deg <= self.cfg.safety.arming_error_deg)
        ok, reason = should_arm(stable, in_cone, error_ok, switch_on, link_alive)
        if not ok:
            self.timer.reset()
            self.armed = False
            self.last_reason = reason
            return False, reason
        self.timer.update(True, dt)
        self.armed = self.timer.elapsed >= self.timer.arming_s
        self.last_reason = "ok" if self.armed else "arming"
        return self.armed, self.last_reason
