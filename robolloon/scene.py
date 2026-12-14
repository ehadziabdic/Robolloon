"""Analytic scene, synthetic rendering and ground truth.

This is a small, deterministic stand-in for CoppeliaSim. It is not photorealistic,
but it is geometrically honest: perspective, resolution, occlusion by the arm,
motion blur when a camera moves, the laser spot and exact boxes all come from
the same 3D scene. That makes the camera comparison meaningful before CoppeliaSim is
installed, and it gives the test suite a backend that runs anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

from robolloon import kinematics as kin


@dataclass
class Balloon:
    id: int
    anchor: np.ndarray
    radius: float
    colour: tuple[int, int, int] = (46, 52, 214)
    phase: float = 0.0
    amplitude: float = 0.0
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))
    popped: bool = False

    def update(self, t: float) -> None:
        if self.amplitude <= 0.0:
            self.center = self.anchor.copy()
            return
        self.center = self.anchor + np.array(
            [
                0.25 * self.amplitude * np.sin(0.7 * t + self.phase),
                self.amplitude * np.sin(1.1 * t + self.phase),
                0.6 * self.amplitude * np.sin(0.9 * t + 0.5 * self.phase),
            ]
        )


@dataclass
class Scene:
    balloons: list[Balloon]
    plane_x: float = 1.0
    backdrop_x: float = 1.45
    time: float = 0.0

    def alive(self) -> list[Balloon]:
        return [balloon for balloon in self.balloons if not balloon.popped]

    def pop(self, balloon_id: int) -> bool:
        for balloon in self.balloons:
            if balloon.id == balloon_id and not balloon.popped:
                balloon.popped = True
                return True
        return False

    def advance(self, dt: float) -> None:
        self.time += float(dt)
        for balloon in self.balloons:
            balloon.update(self.time)

    def centres(self) -> list[tuple[int, np.ndarray]]:
        return [(balloon.id, balloon.center.copy()) for balloon in self.balloons if not balloon.popped]


@dataclass(frozen=True)
class Shot:
    kind: str
    balloon_id: int | None = None
    point: np.ndarray | None = None
    distance: float = float("inf")


def ray_sphere(origin: Sequence[float], direction: Sequence[float],
               centre: Sequence[float], radius: float) -> float | None:
    origin = np.asarray(origin, dtype=float)
    direction = kin.normalise(direction)
    offset = origin - np.asarray(centre, dtype=float)
    b = float(np.dot(offset, direction))
    c = float(np.dot(offset, offset) - radius * radius)
    discriminant = b * b - c
    if discriminant < 0.0:
        return None
    root = np.sqrt(discriminant)
    for t in (-b - root, -b + root):
        if t > 1e-6:
            return float(t)
    return None


def scene_hit(scene: Scene, origin: Sequence[float], direction: Sequence[float]) -> Shot:
    best: Shot = Shot("miss")
    for balloon in scene.alive():
        t = ray_sphere(origin, direction, balloon.center, balloon.radius)
        if t is not None and t < best.distance:
            best = Shot("balloon", balloon.id, np.asarray(origin) + t * kin.normalise(direction), t)
    direction = kin.normalise(direction)
    if abs(direction[0]) > 1e-9:
        t = (scene.backdrop_x - float(origin[0])) / direction[0]
        if t > 1e-6 and t < best.distance:
            best = Shot("backdrop", None, np.asarray(origin) + t * direction, t)
    return best


def make_scene(cfg, seed: int | None = None, scene_id: int | None = None,
               depth_range: tuple[float, float] = (0.75, 1.30),
               y_range: tuple[float, float] = (-0.80, 0.80),
               z_range: tuple[float, float] = (0.28, 0.68),
               motion: float = 0.0, balloons: int | None = None) -> Scene:
    seed = cfg.sim.seed if seed is None else int(seed)
    scene_id = cfg.sim.scene_id if scene_id is None else int(scene_id)
    count = cfg.sim.balloons if balloons is None else int(balloons)
    rng = np.random.default_rng(seed * 100003 + scene_id)
    balloons_out: list[Balloon] = []
    attempts = 0
    while len(balloons_out) < count and attempts < 2000:
        attempts += 1
        centre = np.array(
            [
                rng.uniform(*depth_range),
                rng.uniform(*y_range),
                rng.uniform(*z_range),
            ]
        )
        radius = float(cfg.sim.balloon_radius)
        if any(np.linalg.norm(centre - other.anchor) < 3.0 * radius for other in balloons_out):
            continue
        balloons_out.append(
            Balloon(
                id=len(balloons_out) + 1,
                anchor=centre,
                radius=radius,
                colour=(46, 52, 214),
                phase=float(rng.uniform(0.0, 2.0 * np.pi)),
                amplitude=float(motion),
                center=centre.copy(),
            )
        )
    if not balloons_out:
        raise RuntimeError("could not place any balloons in the scene")
    return Scene(balloons=balloons_out, plane_x=cfg.fusion.plane_x)


def _draw_backdrop(frame: np.ndarray, pose: np.ndarray, intrinsics: np.ndarray,
                   scene: Scene) -> None:
    height, width = frame.shape[:2]
    colour = (58, 62, 66)
    for y in np.arange(-1.4, 1.41, 0.20):
        a = kin.project((scene.backdrop_x, y, 0.0), pose, intrinsics)
        b = kin.project((scene.backdrop_x, y, 1.4), pose, intrinsics)
        if a[2] > 0.1 and b[2] > 0.1 and all(np.isfinite([a[0], a[1], b[0], b[1]])):
            cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), colour, 1, cv2.LINE_AA)
    for z in np.arange(0.0, 1.41, 0.20):
        a = kin.project((scene.backdrop_x, -1.4, z), pose, intrinsics)
        b = kin.project((scene.backdrop_x, 1.4, z), pose, intrinsics)
        if a[2] > 0.1 and b[2] > 0.1 and all(np.isfinite([a[0], a[1], b[0], b[1]])):
            cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), colour, 1, cv2.LINE_AA)


def _projection_radius(intrinsics: np.ndarray, radius: float, depth: float) -> float:
    if depth <= 1e-6:
        return 0.0
    return float(intrinsics[0, 0] * radius / depth)


def _draw_balloon(frame: np.ndarray, centre_px: tuple[int, int], radius_px: int,
                  colour: tuple[int, int, int]) -> None:
    if radius_px < 2:
        return
    cv2.circle(frame, centre_px, radius_px, colour, -1, cv2.LINE_AA)
    dark = tuple(int(c * 0.45) for c in colour)
    cv2.circle(frame, centre_px, radius_px, dark, 1, cv2.LINE_AA)
    # The highlight stays saturated and light red, never pure white, so the
    # white-hot laser spot remains the only low-saturation bright blob.
    highlight = tuple(int(min(255, c * 0.55 + 95)) for c in colour)
    offset = max(1, radius_px // 3)
    cv2.circle(frame, (centre_px[0] - offset, centre_px[1] - offset),
               max(1, radius_px // 4), highlight, -1, cv2.LINE_AA)
    cv2.circle(frame, (centre_px[0] - offset, centre_px[1] - offset),
               max(1, radius_px // 8), (150, 150, 255), -1, cv2.LINE_AA)


def _draw_arm(frame: np.ndarray, pose: np.ndarray, intrinsics: np.ndarray,
              arm: tuple[np.ndarray, np.ndarray, float]) -> None:
    pan_origin, tip, radius = arm
    a = kin.project(pan_origin, pose, intrinsics)
    b = kin.project(tip, pose, intrinsics)
    if a[2] <= 0.1 or b[2] <= 0.1 or not all(np.isfinite([a[0], a[1], b[0], b[1]])):
        return
    thickness = max(2, int(_projection_radius(intrinsics, radius, 0.5 * (a[2] + b[2])) * 2))
    colour = (76, 80, 84)
    cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), colour, thickness, cv2.LINE_AA)
    cv2.circle(frame, (int(a[0]), int(a[1])), max(3, thickness), colour, -1, cv2.LINE_AA)


def draw_spot(frame: np.ndarray, u: float, v: float) -> None:
    if not np.isfinite(u) or not np.isfinite(v):
        return
    point = (int(round(u)), int(round(v)))
    cv2.circle(frame, point, 9, (30, 30, 190), 1, cv2.LINE_AA)
    cv2.circle(frame, point, 6, (90, 90, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, point, 3, (255, 255, 255), -1, cv2.LINE_AA)


def render(scene: Scene, pose: np.ndarray, intrinsics: np.ndarray,
           width: int, height: int, shot: tuple[np.ndarray, np.ndarray] | None = None,
           arm: tuple[np.ndarray, np.ndarray, float] | None = None) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = (34, 37, 40)
    _draw_backdrop(frame, pose, intrinsics, scene)

    drawables: list[tuple[float, str, object]] = []
    for balloon in scene.alive():
        u, v, depth = kin.project(balloon.center, pose, intrinsics)
        distance = float(np.linalg.norm(balloon.center - pose[:3, 3]))
        radius_px = int(round(_projection_radius(intrinsics, balloon.radius, distance)))
        if depth <= 0.1 or radius_px < 2:
            continue
        if -radius_px <= u <= width + radius_px and -radius_px <= v <= height + radius_px:
            drawables.append((depth, "balloon", (u, v, radius_px, balloon.colour)))
    if arm is not None:
        pan_origin, tip, radius = arm
        a = kin.project(pan_origin, pose, intrinsics)
        b = kin.project(tip, pose, intrinsics)
        if a[2] > 0.1 and b[2] > 0.1:
            drawables.append((0.5 * (a[2] + b[2]), "arm", arm))

    for _, kind, payload in sorted(drawables, key=lambda item: item[0], reverse=True):
        if kind == "balloon":
            u, v, radius_px, colour = payload  # type: ignore[misc]
            _draw_balloon(frame, (int(u), int(v)), radius_px, colour)
        else:
            _draw_arm(frame, pose, intrinsics, payload)  # type: ignore[arg-type]

    if shot is not None:
        origin, direction = shot
        hit = scene_hit(scene, origin, direction)
        if hit.point is not None:
            u, v, depth = kin.project(hit.point, pose, intrinsics)
            if depth > 0.05:
                draw_spot(frame, u, v)
    return frame


def boxes(scene: Scene, pose: np.ndarray, intrinsics: np.ndarray,
          width: int, height: int) -> list[dict]:
    out: list[dict] = []
    for balloon in scene.alive():
        u, v, depth = kin.project(balloon.center, pose, intrinsics)
        distance = float(np.linalg.norm(balloon.center - pose[:3, 3]))
        radius_px = _projection_radius(intrinsics, balloon.radius, distance)
        if depth <= 0.1 or radius_px < 2.0 or not np.isfinite(u):
            continue
        if not (-radius_px <= u <= width + radius_px and -radius_px <= v <= height + radius_px):
            continue
        size = 2.0 * radius_px
        out.append(
            {
                "id": balloon.id,
                "u": float(u),
                "v": float(v),
                "w": float(size),
                "h": float(size),
                "radius_px": float(radius_px),
                "depth": float(depth),
                "center": balloon.center.copy(),
            }
        )
    return out


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0
