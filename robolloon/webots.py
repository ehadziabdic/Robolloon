"""Webots side of the device interfaces.

Only the pure conversions can run without Webots, so they live at the top of
the module and are tested directly. The device classes take injected Webots
objects, which keeps them importable and reviewable on a machine without the
simulator.

World conventions are converted in one place: ``from_webots`` for points,
``camera_pose_from_webots`` for camera poses. The controller must never mix the
two frames by hand.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from robolloon import export_models, kinematics as kin


def camera_pose_from_webots(pose: np.ndarray) -> np.ndarray:
    """Convert a Webots world camera pose to OpenCV camera axes."""
    return (
        export_models.R_WEB_FROM_OURS.T
        @ np.asarray(pose, dtype=float)
        @ export_models.CAMERA_FLIP
    )


def camera_pose_to_webots(pose: np.ndarray) -> np.ndarray:
    return (
        export_models.R_WEB_FROM_OURS
        @ np.asarray(pose, dtype=float)
        @ export_models.CAMERA_FLIP
    )


def image_to_bgr(raw: bytes | bytearray | memoryview, width: int, height: int) -> np.ndarray:
    """Webots returns BGRA bytes, top row first."""
    buffer = np.frombuffer(raw, dtype=np.uint8)
    expected = int(width) * int(height) * 4
    if buffer.size < expected:
        raise ValueError(f"camera image has {buffer.size} bytes, expected {expected}")
    image = buffer[:expected].reshape((int(height), int(width), 4))
    return image[:, :, :3].copy()


def pose_from_translation_rotation(translation, rotation: np.ndarray) -> np.ndarray:
    """Build a project-frame OpenCV camera pose from Webots world values."""
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(rotation, dtype=float)
    pose[:3, 3] = np.asarray(translation, dtype=float)
    return camera_pose_from_webots(pose)


class WebotsFrameSource:
    """Reads enabled Webots cameras. The caller owns the robot step."""

    def __init__(self, cameras: dict, timestep_ms: int = 33):
        self.cameras = dict(cameras)
        self.timestep_ms = int(timestep_ms)
        self._enabled = False

    def enable(self) -> None:
        for camera in self.cameras.values():
            camera.enable(self.timestep_ms)
        self._enabled = True

    def read(self, view: str = "external") -> np.ndarray:
        if not self._enabled:
            self.enable()
        camera = self.cameras[view]
        return image_to_bgr(camera.getImage(), camera.getWidth(), camera.getHeight())

    def close(self) -> None:
        for camera in self.cameras.values():
            camera.disable()
        self._enabled = False


class WebotsGimbal:
    """Position motors in radians; the project sign convention is preserved."""

    def __init__(self, pan_motor, pitch_motor, pan_sensor, pitch_sensor):
        self.pan_motor = pan_motor
        self.pitch_motor = pitch_motor
        self.pan_sensor = pan_sensor
        self.pitch_sensor = pitch_sensor

    def command(self, yaw: float, pitch: float) -> None:
        self.pan_motor.setPosition(float(yaw))
        self.pitch_motor.setPosition(float(pitch))

    def state(self) -> tuple[float, float]:
        return float(self.pan_sensor.getValue()), float(self.pitch_sensor.getValue())


class WebotsGroundTruth:
    """Supervisor-based truth: node positions, projected boxes, geometric ray tests.

    ``world_pose_of_camera`` and ``intrinsics`` are callables that take a view
    name. When both are supplied, ``boxes`` projects the supervisor balloon
    centres through that camera, so detection matching needs no Recognition
    node. Without them, ``boxes`` returns an empty list and only the hit
    evaluator is available.
    """

    def __init__(self, balloon_nodes: dict, backdrop_x: float,
                 radius: float, world_pose_of_camera=None, intrinsics=None):
        self.balloon_nodes = dict(balloon_nodes)
        self.backdrop_x = float(backdrop_x)
        self.radius = float(radius)
        self.world_pose_of_camera = world_pose_of_camera
        self.intrinsics = intrinsics

    def balloon_pose(self, balloon_id: int):
        node = self.balloon_nodes.get(int(balloon_id))
        if node is None:
            return None
        return export_models.from_webots(node.getField("translation").getSFVec3f())

    def boxes(self, view: str = "external") -> list[dict]:
        if self.world_pose_of_camera is None or self.intrinsics is None:
            return []
        pose = self.world_pose_of_camera(view)
        intrinsics = self.intrinsics(view)
        width = 2.0 * float(intrinsics[0, 2]) + 1.0
        height = 2.0 * float(intrinsics[1, 2]) + 1.0
        out: list[dict] = []
        for balloon_id in self.balloon_nodes:
            centre = self.balloon_pose(balloon_id)
            if centre is None:
                continue
            u, v, depth = kin.project(centre, pose, intrinsics)
            if depth <= 1e-6 or not kin.in_image(u, v, width, height):
                continue
            pixel_radius = float(intrinsics[0, 0]) * self.radius / depth
            out.append({
                "id": int(balloon_id),
                "u": float(u),
                "v": float(v),
                "w": 2.0 * pixel_radius,
                "h": 2.0 * pixel_radius,
                "radius_px": pixel_radius,
            })
        return out

    def shot_hit(self, origin, direction) -> int | str | None:
        origin = np.asarray(origin, dtype=float)
        direction = kin.normalise(direction)
        best_t = float("inf")
        best_id = None
        for balloon_id in self.balloon_nodes:
            centre = self.balloon_pose(balloon_id)
            if centre is None:
                continue
            offset = origin - centre
            b = float(np.dot(offset, direction))
            c = float(np.dot(offset, offset) - self.radius ** 2)
            discriminant = b * b - c
            if discriminant < 0.0:
                continue
            root = float(np.sqrt(discriminant))
            for t in (-b - root, -b + root):
                if 1e-6 < t < best_t:
                    best_t = t
                    best_id = balloon_id
        if best_id is not None:
            return best_id
        if abs(direction[0]) > 1e-9:
            t = (self.backdrop_x - float(origin[0])) / direction[0]
            if t > 1e-6 and t < best_t:
                return "backdrop"
        return None


def controller_step(robot, timestep_ms: int) -> None:
    """One Webots step, kept as a named function for the controller script."""
    robot.step(int(timestep_ms))


def local_camera_pose(offset: Sequence[float], forward=(1.0, 0.0, 0.0)) -> np.ndarray:
    """Camera pose in the tilt frame, looking along the tool +X axis."""
    offset = np.asarray(offset, dtype=float)
    return kin.look_at_pose(offset, offset + np.asarray(forward, dtype=float))
