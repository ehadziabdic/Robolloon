"""Rigid transforms, gimbal kinematics and pinhole camera geometry.

Frame conventions
-----------------
World     : right-handed, +Z up, metres.
Pan frame : world rotated by the pan angle about +Z.
Tilt frame: pan frame translated by L1 along +Z, then rotated by -pitch about
            +Y. Its +X axis is the beam direction and its +Z axis is up in the
            tilt plane.
Camera    : OpenCV pinhole, +X right, +Y down, +Z along the optical axis.

Sign convention: pitch is positive upwards. The forward kinematics therefore
uses ``ry(-pitch)``, which keeps the analytic inverse kinematics readable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

Transform = np.ndarray
Ray = tuple[np.ndarray, np.ndarray]


def rz(angle: float) -> Transform:
    c, s = np.cos(angle), np.sin(angle)
    return np.array(
        [[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )


def ry(angle: float) -> Transform:
    c, s = np.cos(angle), np.sin(angle)
    return np.array(
        [[c, 0.0, s, 0.0], [0.0, 1.0, 0.0, 0.0], [-s, 0.0, c, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )


def rx(angle: float) -> Transform:
    c, s = np.cos(angle), np.sin(angle)
    return np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, c, -s, 0.0], [0.0, s, c, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )


def translation(x: float, y: float, z: float) -> Transform:
    out = np.eye(4)
    out[:3, 3] = (x, y, z)
    return out


def compose(*transforms: Transform) -> Transform:
    out = np.eye(4)
    for transform in transforms:
        out = out @ transform
    return out


def invert(transform: Transform) -> Transform:
    rotation = transform[:3, :3]
    out = np.eye(4)
    out[:3, :3] = rotation.T
    out[:3, 3] = -rotation.T @ transform[:3, 3]
    return out


def apply(transform: Transform, point: Sequence[float]) -> np.ndarray:
    return (transform @ np.array([*point, 1.0]))[:3]


def normalise(vector: Sequence[float]) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if norm < 1e-12:
        raise ValueError("cannot normalise a zero vector")
    return vector / norm


def look_at_pose(position: Sequence[float], target: Sequence[float],
                 up: Sequence[float] = (0.0, 0.0, 1.0)) -> Transform:
    """Build T_WC in OpenCV camera convention (+Z forward, +Y down)."""
    position = np.asarray(position, dtype=float)
    forward = np.asarray(target, dtype=float) - position
    z_axis = normalise(forward)
    up = np.asarray(up, dtype=float)
    x_axis = np.cross(z_axis, up)
    if np.linalg.norm(x_axis) < 1e-9:
        up = np.array([0.0, 1.0, 0.0])
        x_axis = np.cross(z_axis, up)
    x_axis = normalise(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    pose = np.eye(4)
    pose[:3, 0] = x_axis
    pose[:3, 1] = y_axis
    pose[:3, 2] = z_axis
    pose[:3, 3] = position
    return pose


def axis_angle(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """Return (x, y, z, angle) for a rotation matrix, angle in radians."""
    trace = float(np.trace(rotation))
    cos_angle = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
    angle = float(np.arccos(cos_angle))
    if angle < 1e-9:
        return (0.0, 0.0, 1.0, 0.0)
    if abs(np.pi - angle) < 1e-6:
        # Near pi the antisymmetric part vanishes; use the largest diagonal.
        diagonal = np.diag(rotation)
        axis = np.zeros(3)
        axis[int(np.argmax(diagonal))] = 1.0
        axis = rotation @ axis + axis
        return (*normalise(axis), angle)
    axis = np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ]
    ) / (2.0 * np.sin(angle))
    return (*normalise(axis), angle)


@dataclass(frozen=True)
class Geometry:
    base_pose: Transform
    pan_origin: np.ndarray
    pan_rotation: np.ndarray
    L1: float
    L2: float
    pan_limit: float = np.deg2rad(90.0)
    pitch_limit: float = np.deg2rad(45.0)

    @classmethod
    def from_config(cls, gimbal) -> "Geometry":
        base = np.eye(4)
        base[:3, 3] = np.asarray(gimbal.base, dtype=float)
        return cls(
            base_pose=base,
            pan_origin=base[:3, 3].copy(),
            pan_rotation=base[:3, :3].copy(),
            L1=float(gimbal.L1),
            L2=float(gimbal.L2),
            pan_limit=float(np.deg2rad(gimbal.pan_limit_deg)),
            pitch_limit=float(np.deg2rad(gimbal.pitch_limit_deg)),
        )

    @property
    def tip_offset(self) -> np.ndarray:
        return np.array([self.L2, 0.0, 0.0])


def forward(q: Sequence[float], geo: Geometry) -> tuple[np.ndarray, np.ndarray]:
    """Return the laser tip position and the unit beam direction in world."""
    yaw, pitch = float(q[0]), float(q[1])
    tilt = geo.base_pose @ rz(yaw) @ translation(0, 0, geo.L1) @ ry(-pitch)
    tip = apply(tilt, geo.tip_offset)
    direction = normalise(tilt[:3, :3] @ np.array([1.0, 0.0, 0.0]))
    return tip, direction


def tool_pose(q: Sequence[float], geo: Geometry) -> Transform:
    """Pose of the tilt frame (origin at the tilt pivot, +X along the beam)."""
    return compose(
        geo.base_pose,
        rz(float(q[0])),
        translation(0, 0, geo.L1),
        ry(-float(q[1])),
    )


def inverse(point: Sequence[float], geo: Geometry) -> np.ndarray:
    """Analytic pan and pitch that put the beam line through ``point``."""
    local = geo.pan_rotation.T @ (np.asarray(point, dtype=float) - geo.pan_origin)
    yaw = np.arctan2(local[1], local[0])
    horizontal = float(np.hypot(local[0], local[1]))
    pitch = np.arctan2(float(local[2]) - geo.L1, horizontal)
    return np.array([yaw, pitch])


def clamp_joints(q: Sequence[float], geo: Geometry) -> tuple[np.ndarray, bool]:
    yaw = float(np.clip(q[0], -geo.pan_limit, geo.pan_limit))
    pitch = float(np.clip(q[1], -geo.pitch_limit, geo.pitch_limit))
    clamped = np.array([yaw, pitch])
    return clamped, not np.allclose(clamped, np.asarray(q, dtype=float), atol=1e-12)


def beam_point(q: Sequence[float], geo: Geometry, distance: float) -> np.ndarray:
    origin, direction = forward(q, geo)
    return origin + distance * direction


def bearing_angles(q: Sequence[float], geo: Geometry) -> np.ndarray:
    """Azimuth and elevation of the beam in the pan frame."""
    _, direction = forward(q, geo)
    local = geo.pan_rotation.T @ direction
    azimuth = np.arctan2(local[1], local[0])
    elevation = np.arctan2(local[2], np.hypot(local[0], local[1]))
    return np.array([azimuth, elevation])


def angular_error(direction_a: Sequence[float], direction_b: Sequence[float]) -> float:
    """Angle between two directions in radians."""
    a = normalise(direction_a)
    b = normalise(direction_b)
    return float(np.arccos(np.clip(float(np.dot(a, b)), -1.0, 1.0)))


# ---------------------------------------------------------------------------
# Camera model


def camera_intrinsics(width: int, height: int, fov_deg: float) -> np.ndarray:
    """Intrinsics from a horizontal field of view, Webots convention."""
    fov = np.deg2rad(float(fov_deg))
    vfov = 2.0 * np.arctan(np.tan(fov / 2.0) * float(height) / float(width))
    fx = (width - 1) / (2.0 * np.tan(fov / 2.0))
    fy = (height - 1) / (2.0 * np.tan(vfov / 2.0))
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def camera_ray(u: float, v: float, pose: Transform, intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unproject a pixel into a world ray (origin, unit direction)."""
    x = (float(u) - intrinsics[0, 2]) / intrinsics[0, 0]
    y = (float(v) - intrinsics[1, 2]) / intrinsics[1, 1]
    local = np.array([x, y, 1.0])
    direction = normalise(pose[:3, :3] @ local)
    return pose[:3, 3].copy(), direction


def project(point: Sequence[float], pose: Transform, intrinsics: np.ndarray) -> tuple[float, float, float]:
    """Project a world point to (u, v, depth). Depth is the camera Z."""
    local = pose[:3, :3].T @ (np.asarray(point, dtype=float) - pose[:3, 3])
    if local[2] <= 1e-9:
        return float("nan"), float("nan"), float(local[2])
    u = intrinsics[0, 0] * local[0] / local[2] + intrinsics[0, 2]
    v = intrinsics[1, 1] * local[1] / local[2] + intrinsics[1, 2]
    return float(u), float(v), float(local[2])


def in_image(u: float, v: float, width: int, height: int, margin: float = 0.0) -> bool:
    return np.isfinite(u) and np.isfinite(v) and (
        margin <= u < width - margin and margin <= v < height - margin
    )


def intersect_plane(origin: Sequence[float], direction: Sequence[float],
                    plane_x: float) -> tuple[float, np.ndarray] | None:
    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)
    if abs(direction[0]) < 1e-9:
        return None
    t = (plane_x - origin[0]) / direction[0]
    if t <= 0:
        return None
    return float(t), origin + t * direction


def range_from_radius(fx: float, true_radius: float, pixel_radius: float) -> float | None:
    """Monocular depth from a known object radius; None when unreliable."""
    if pixel_radius is None or pixel_radius < 2.0 or true_radius <= 0:
        return None
    return float(fx * true_radius / pixel_radius)


# ---------------------------------------------------------------------------
# Image Jacobian


def image_bearing(q: Sequence[float], geo: Geometry, pose: Transform | Callable,
                  intrinsics: np.ndarray, distance: float = 2.0) -> np.ndarray:
    point = beam_point(q, geo, distance)
    camera_pose = pose(q) if callable(pose) else pose
    u, v, _ = project(point, camera_pose, intrinsics)
    return np.array([u, v])


def image_jacobian(q: Sequence[float], geo: Geometry, pose: Transform | Callable,
                   intrinsics: np.ndarray, distance: float = 2.0,
                   eps: float = 1e-4) -> np.ndarray:
    """d(u, v) / d(yaw, pitch), central differences in radians."""
    q = np.asarray(q, dtype=float)
    jac = np.zeros((2, 2))
    for axis in range(2):
        plus = q.copy()
        minus = q.copy()
        plus[axis] += eps
        minus[axis] -= eps
        jac[:, axis] = (
            image_bearing(plus, geo, pose, intrinsics, distance)
            - image_bearing(minus, geo, pose, intrinsics, distance)
        ) / (2.0 * eps)
    return jac


# ---------------------------------------------------------------------------
# Multi-view geometry


@dataclass(frozen=True)
class Triangulation:
    point: np.ndarray
    residual: float
    max_angle_deg: float
    count: int


def ray_distance(point: Sequence[float], origin: Sequence[float], direction: Sequence[float]) -> float:
    point = np.asarray(point, dtype=float)
    origin = np.asarray(origin, dtype=float)
    direction = normalise(direction)
    offset = point - origin
    return float(np.linalg.norm(offset - np.dot(offset, direction) * direction))


def triangulate(rays: Iterable[Ray]) -> Triangulation:
    """Least-squares intersection of two or more rays."""
    rays = [(np.asarray(o, dtype=float), normalise(d)) for o, d in rays]
    if not rays:
        raise ValueError("triangulate needs at least one ray")
    matrix = np.zeros((3, 3))
    vector = np.zeros(3)
    for origin, direction in rays:
        projector = np.eye(3) - np.outer(direction, direction)
        matrix += projector
        vector += projector @ origin
    point, *_ = np.linalg.lstsq(matrix, vector, rcond=None)
    residual = float(np.sqrt(np.mean([ray_distance(point, o, d) ** 2 for o, d in rays])))
    max_angle = 0.0
    for i in range(len(rays)):
        for j in range(i + 1, len(rays)):
            angle = angular_error(rays[i][1], rays[j][1])
            max_angle = max(max_angle, angle)
    return Triangulation(point=point, residual=residual,
                         max_angle_deg=float(np.rad2deg(max_angle)), count=len(rays))


def angular_size_to_range(fx: float, true_radius: float, pixel_radius: float) -> float | None:
    return range_from_radius(fx, true_radius, pixel_radius)
