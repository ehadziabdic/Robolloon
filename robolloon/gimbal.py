"""Gimbal controller: analytic aim, rate limit and image-Jacobian feedforward.

The inverse kinematics gives a joint target. The rate limit is the physical
servo constraint. The feedforward term converts the tracker's pixel velocity
into a joint velocity through the image Jacobian, which is the differential
kinematics part of the report.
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


class GimbalController:
    def __init__(self, device, geo: kin.Geometry, cfg, rig=None, view: str | None = None):
        self.device = device
        self.geo = geo
        self.max_rate = float(np.deg2rad(cfg.gimbal.max_rate_deg_s))
        self.rig = rig
        self.view = view
        self.lam = 1e-3
        self.q = np.array(device.state(), dtype=float)

    def reset(self, q: Sequence[float] = (0.0, 0.0)) -> None:
        self.q = np.asarray(q, dtype=float)
        self.device.command(float(self.q[0]), float(self.q[1]))

    def aim(self, point: Sequence[float], dt: float,
            pixel_rate: Sequence[float] | None = None,
            distance: float = 2.0) -> AimResult:
        dt = max(float(dt), 1e-6)
        q_des, out_of_workspace = kin.clamp_joints(kin.inverse(point, self.geo), self.geo)
        target = q_des.copy()
        if pixel_rate is not None and self.rig is not None and self.view is not None:
            pose = self.rig.pose(self.view, self.q, self.geo)
            jac = kin.image_jacobian(self.q, self.geo, pose,
                                     self.rig.intrinsics(self.view), distance)
            matrix = jac.T @ jac + self.lam * np.eye(2)
            try:
                qdot = np.linalg.solve(matrix, jac.T @ np.asarray(pixel_rate, dtype=float))
            except np.linalg.LinAlgError:
                qdot = np.zeros(2)
            target = target + np.clip(qdot, -self.max_rate, self.max_rate) * dt
            target, _ = kin.clamp_joints(target, self.geo)
        delta = target - self.q
        step = self.max_rate * dt
        limited = bool(np.any(np.abs(delta) > step + 1e-12))
        q_cmd = self.q + np.clip(delta, -step, step)
        self.device.command(float(q_cmd[0]), float(q_cmd[1]))
        self.q = q_cmd
        return AimResult(q_des=q_des, q_cmd=q_cmd.copy(), limited=limited,
                         out_of_workspace=out_of_workspace)

    def hold(self) -> AimResult:
        q = self.q.copy()
        self.device.command(float(q[0]), float(q[1]))
        return AimResult(q_des=q, q_cmd=q, limited=False, out_of_workspace=False)

    def move_to(self, yaw: float, pitch: float, dt: float) -> AimResult:
        delta = np.array([float(yaw), float(pitch)]) - self.q
        step = self.max_rate * max(float(dt), 1e-6)
        q_cmd = self.q + np.clip(delta, -step, step)
        self.device.command(float(q_cmd[0]), float(q_cmd[1]))
        self.q = q_cmd
        return AimResult(q_des=np.array([yaw, pitch]), q_cmd=q_cmd.copy(),
                         limited=bool(np.any(np.abs(delta) > step + 1e-12)),
                         out_of_workspace=False)
