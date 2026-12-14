"""Frame sources: video, image folder, webcam and the synthetic scene."""

from __future__ import annotations

import pathlib
from typing import Iterable

import cv2
import numpy as np

from robolloon import kinematics as kin
from robolloon import scene as scene_module


class VideoSource:
    def __init__(self, path: str | pathlib.Path):
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise IOError(f"cannot open video source {path}")

    def read(self, view: str = "external") -> np.ndarray:
        ok, frame = self.capture.read()
        if not ok:
            raise IOError("video source ended")
        return frame

    def close(self) -> None:
        self.capture.release()


class ImageDirSource:
    def __init__(self, folder: str | pathlib.Path):
        self.paths = sorted(pathlib.Path(folder).glob("*"))
        self.paths = [p for p in self.paths if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
        if not self.paths:
            raise IOError(f"no images in {folder}")
        self.index = 0

    def read(self, view: str = "external") -> np.ndarray:
        path = self.paths[self.index % len(self.paths)]
        self.index += 1
        frame = cv2.imread(str(path))
        if frame is None:
            raise IOError(f"cannot decode {path}")
        return frame

    def close(self) -> None:
        return None


class WebcamSource:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480):
        self.capture = cv2.VideoCapture(index)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.capture.isOpened():
            raise IOError(f"cannot open camera {index}")

    def read(self, view: str = "external") -> np.ndarray:
        ok, frame = self.capture.read()
        if not ok:
            raise IOError("camera read failed")
        return frame

    def close(self) -> None:
        self.capture.release()


class SyntheticSource:
    """Renders a scene through the rig and also serves ground truth."""

    def __init__(self, scene: scene_module.Scene, rig, geo: kin.Geometry, gimbal,
                 views: Iterable[str] | None = None, draw_arm: bool = True):
        self.scene = scene
        self.rig = rig
        self.geo = geo
        self.gimbal = gimbal
        self.views = list(views) if views is not None else list(rig.views)
        self.draw_arm = bool(draw_arm)
        self._shot: tuple[np.ndarray, np.ndarray] | None = None

    def set_shot(self, origin, direction) -> None:
        self._shot = (np.asarray(origin, dtype=float), np.asarray(direction, dtype=float))

    def clear_shot(self) -> None:
        self._shot = None

    def advance(self, dt: float) -> None:
        self.scene.advance(dt)

    def read(self, view: str = "external") -> np.ndarray:
        q = self.gimbal.state()
        camera = self.rig.view(view)
        pose = camera.pose(q, self.geo)
        arm = None
        if self.draw_arm:
            tip, _ = kin.forward(q, self.geo)
            arm = (self.geo.pan_origin, tip, 0.03)
        return scene_module.render(self.scene, pose, camera.intrinsics,
                                   camera.width, camera.height, self._shot, arm)

    def boxes(self, view: str = "external") -> list[dict]:
        q = self.gimbal.state()
        camera = self.rig.view(view)
        pose = camera.pose(q, self.geo)
        return scene_module.boxes(self.scene, pose, camera.intrinsics, camera.width, camera.height)

    def shot_hit(self, origin, direction) -> int | str | None:
        hit = scene_module.scene_hit(self.scene, origin, direction)
        return hit.balloon_id if hit.kind == "balloon" else (hit.kind if hit.kind == "backdrop" else None)

    def balloon_pose(self, balloon_id: int):
        for balloon in self.scene.balloons:
            if balloon.id == balloon_id:
                return balloon.center.copy()
        return None

    def pop(self, balloon_id: int) -> bool:
        return self.scene.pop(int(balloon_id))

    def close(self) -> None:
        return None
