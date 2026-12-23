"""Gimbal controller: analytic aim, rate limit and image-Jacobian feedforward.

Two motion laws share this controller, selected by ``gimbal.accel_deg_s2``:

- ``accel_deg_s2 = 0`` (baseline): deadbeat position step. The joints move
  toward the IK target (plus the pixel-Jacobian feedforward shift) by at most
  ``max_rate * dt``. This is the original law, reproduced exactly.
- ``accel_deg_s2 > 0`` (shaped): a velocity-state shaper. Desired joint
  velocity is feedforward (pixel Jacobian term plus an optional joint-rate
  feedforward from the world tracker) plus a proportional term on position
  error, clipped to ``max_rate``. The velocity state then moves toward the
  desired value under an acceleration clamp (and an optional jerk clamp),
  so pop handovers brake and reverse smoothly instead of slamming to full
  slew in one tick. A per-axis deadband stops detector-noise chatter.

Either way the controller records the commanded joint rate, acceleration
and jerk of every tick (``last_rate`` / ``last_accel`` / ``last_jerk``, rad
units). In CoppeliaSim the joints are kinematic, so these are command-space
proxies for servo load, not measured torque.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from robolloon import kinematics as kin


@dataclass(frozen=True)
class AimResult:
    q_des: np.ndarray
    q_cmd: np.ndarray
    limited: bool
    out_of_workspace: bool


def _get(cfg, name: str, default: float) -> float:
    return float(getattr(cfg.gimbal, name, default))


class GimbalController:
    def __init__(self, device, geo: kin.Geometry, cfg, rig=None, view: str | None = None):
        self.device = device
        self.geo = geo
        self.max_rate = float(np.deg2rad(cfg.gimbal.max_rate_deg_s))
        self.accel = float(np.deg2rad(_get(cfg, "accel_deg_s2", 0.0)))
        self.pos_gain = _get(cfg, "pos_gain_s", 25.0)
        self.deadband = float(np.deg2rad(_get(cfg, "deadband_deg", 0.1)))
        self.jerk = float(np.deg2rad(_get(cfg, "jerk_deg_s3", 0.0)))
        self.rig = rig
        self.view = view
        self.lam = 1e-3
        self.q = np.array(device.state(), dtype=float)
        self.qdot = np.zeros(2)
        self._accel_cmd = np.zeros(2)
        self.last_rate = np.zeros(2)
        self.last_accel = np.zeros(2)
        self.last_jerk = np.zeros(2)
        self._prev_accel = np.zeros(2)

    def reset(self, q: Sequence[float] = (0.0, 0.0)) -> None:
        self.q = np.asarray(q, dtype=float)
        self.qdot = np.zeros(2)
        self._accel_cmd = np.zeros(2)
        self.last_rate = np.zeros(2)
        self.last_accel = np.zeros(2)
        self.last_jerk = np.zeros(2)
        self._prev_accel = np.zeros(2)
        self.device.command(float(self.q[0]), float(self.q[1]))

    # -- telemetry ---------------------------------------------------------
    def _record(self, q_before: np.ndarray, q_after: np.ndarray, dt: float) -> None:
        rate = (np.asarray(q_after, dtype=float) - np.asarray(q_before, dtype=float)) / dt
        accel = (rate - self.last_rate) / dt
        jerk = (accel - self._prev_accel) / dt
        self.last_rate = rate
        self.last_accel = accel
        self.last_jerk = jerk
        self._prev_accel = accel

    # -- shaped step --------------------------------------------------------
    def _shaped_step(self, q_des: np.ndarray, ff_rate: np.ndarray, dt: float):
        """One accel-limited tick toward ``q_des``. Returns (q_cmd, limited).

        The tick is integrated in substeps (about 1000 Hz) so the velocity
        profile is continuous at tick boundaries: a braking-distance cap
        ``sqrt(2 * accel * |error|)`` on the closing speed makes the joint
        decelerate at exactly the accel limit and arrive at rest inside the
        deadband, instead of a proportional law demanding an instant stop.
        """
        ff_rate = np.clip(np.asarray(ff_rate, dtype=float), -self.max_rate, self.max_rate)
        q_des = np.asarray(q_des, dtype=float)
        q_int = self.q.copy()
        qdot = self.qdot.copy()
        steps = int(np.clip(np.ceil(dt / (1.0 / 1000.0)), 1, 50))
        h = dt / steps
        saturated = False
        for _ in range(steps):
            error = q_des - q_int
            inside = np.abs(error) < self.deadband
            # Closing-speed cap from the braking distance to the deadband edge.
            cap = np.sqrt(2.0 * self.accel * np.maximum(np.abs(error) - self.deadband, 0.0))
            v_rel = np.clip(self.pos_gain * error, -cap, cap)
            v_rel = np.where(inside, 0.0, v_rel)
            v_des = np.clip(ff_rate + v_rel, -self.max_rate, self.max_rate)
            saturated = saturated or bool(np.any(np.abs(ff_rate + v_rel) >= self.max_rate - 1e-12))
            a_des = (v_des - qdot) / h
            a_cmd = np.clip(a_des, -self.accel, self.accel)
            if self.jerk > 0.0:
                a_cmd = np.clip(
                    a_cmd,
                    self._accel_cmd - self.jerk * h,
                    self._accel_cmd + self.jerk * h,
                )
            self._accel_cmd = a_cmd
            qdot = np.clip(qdot + a_cmd * h, -self.max_rate, self.max_rate)
            q_int = q_int + qdot * h
        q_cmd, clamped = kin.clamp_joints(q_int, self.geo)
        if clamped:
            limits = np.array([self.geo.pan_limit, self.geo.pitch_limit])
            for axis in range(2):
                if abs(q_cmd[axis]) >= limits[axis] - 1e-12 and np.sign(qdot[axis]) == np.sign(q_cmd[axis]):
                    qdot[axis] = 0.0
        self.qdot = qdot
        return q_cmd, saturated

    def _pixel_qdot(self, pixel_rate, distance: float) -> np.ndarray:
        if pixel_rate is None or self.rig is None or self.view is None:
            return np.zeros(2)
        pose = self.rig.pose(self.view, self.q, self.geo)
        jac = kin.image_jacobian(self.q, self.geo, pose,
                                 self.rig.intrinsics(self.view), distance)
        matrix = jac.T @ jac + self.lam * np.eye(2)
        try:
            qdot = np.linalg.solve(matrix, jac.T @ np.asarray(pixel_rate, dtype=float))
        except np.linalg.LinAlgError:
            qdot = np.zeros(2)
        return np.clip(qdot, -self.max_rate, self.max_rate)

    # -- commands -----------------------------------------------------------
    def aim(self, point: Sequence[float], dt: float,
            pixel_rate: Sequence[float] | None = None,
            distance: float = 2.0,
            joint_rate: Sequence[float] | None = None) -> AimResult:
        dt = max(float(dt), 1e-6)
        q_before = self.q.copy()
        q_des, out_of_workspace = kin.clamp_joints(kin.inverse(point, self.geo), self.geo)
        pixel_qdot = self._pixel_qdot(pixel_rate, distance)
        if self.accel > 0.0:
            ff_rate = pixel_qdot.copy()
            if joint_rate is not None:
                ff_rate = ff_rate + np.asarray(joint_rate, dtype=float)
            q_cmd, limited = self._shaped_step(q_des, ff_rate, dt)
        else:
            # Baseline deadbeat law, unchanged: pixel feedforward shifts the
            # target by one tick, then a rate-limited position step.
            target = q_des.copy()
            if pixel_rate is not None and self.rig is not None and self.view is not None:
                target = target + pixel_qdot * dt
                target, _ = kin.clamp_joints(target, self.geo)
            delta = target - self.q
            step = self.max_rate * dt
            limited = bool(np.any(np.abs(delta) > step + 1e-12))
            q_cmd = self.q + np.clip(delta, -step, step)
            self.qdot = (q_cmd - self.q) / dt
        self.device.command(float(q_cmd[0]), float(q_cmd[1]))
        self._record(q_before, q_cmd, dt)
        if self.accel <= 0.0:
            self._accel_cmd = self.last_accel.copy()
        self.q = q_cmd
        return AimResult(q_des=q_des, q_cmd=q_cmd.copy(), limited=limited,
                         out_of_workspace=out_of_workspace)

    def hold(self, dt: float = 1.0 / 30.0) -> AimResult:
        dt = max(float(dt), 1e-6)
        q_before = self.q.copy()
        q = self.q.copy()
        if self.accel > 0.0:
            q_cmd, _ = self._shaped_step(q, np.zeros(2), dt)
        else:
            q_cmd = q
            self.qdot = np.zeros(2)
        self.device.command(float(q_cmd[0]), float(q_cmd[1]))
        self._record(q_before, q_cmd, dt)
        if self.accel <= 0.0:
            self._accel_cmd = self.last_accel.copy()
        self.q = q_cmd
        return AimResult(q_des=q, q_cmd=q_cmd.copy(), limited=False, out_of_workspace=False)

    def move_to(self, yaw: float, pitch: float, dt: float) -> AimResult:
        dt = max(float(dt), 1e-6)
        q_before = self.q.copy()
        target = np.array([float(yaw), float(pitch)])
        q_des, _ = kin.clamp_joints(target, self.geo)
        if self.accel > 0.0:
            q_cmd, limited = self._shaped_step(q_des, np.zeros(2), dt)
        else:
            delta = target - self.q
            step = self.max_rate * dt
            limited = bool(np.any(np.abs(delta) > step + 1e-12))
            q_cmd = self.q + np.clip(delta, -step, step)
            self.qdot = (q_cmd - self.q) / dt
        self.device.command(float(q_cmd[0]), float(q_cmd[1]))
        self._record(q_before, q_cmd, dt)
        if self.accel <= 0.0:
            self._accel_cmd = self.last_accel.copy()
        self.q = q_cmd
        return AimResult(q_des=np.array([yaw, pitch]), q_cmd=q_cmd.copy(),
                         limited=limited, out_of_workspace=False)
