"""Camera views, the rig, and multi-view target estimation.

Three mounts are modelled:

``external``
    A fixed tripod that sees the robot and the whole workspace.
``mast``
    A fixed camera on a mast attached to the robot base.
``tcp``
    A camera on the tilt link, looking along the beam, so its pose depends on
    the joint angles.

The rig turns a pixel in a named view into a world ray, and the estimator turns
one or more observations into a 3D target. Depth comes from triangulation when
the rays are not nearly parallel, then from the known balloon radius, then from
the configured plane. That order is the whole point of the camera study.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Iterable, Sequence

import numpy as np

from robolloon import kinematics as kin


@dataclass(frozen=True)
class CameraView:
    name: str
    kind: str
    width: int
    height: int
    fov_deg: float
    intrinsics: np.ndarray
    position: np.ndarray | None = None
    look_at: np.ndarray | None = None
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    fixed_pose: np.ndarray | None = None

    def pose(self, q: Sequence[float], geo: kin.Geometry) -> np.ndarray:
        if self.fixed_pose is not None:
            return self.fixed_pose
        tilt = kin.tool_pose(q, geo)
        rotation = tilt[:3, :3]
        position = tilt[:3, 3] + rotation @ self.offset
        forward = rotation @ np.array([1.0, 0.0, 0.0])
        up = rotation @ np.array([0.0, 0.0, 1.0])
        return kin.look_at_pose(position, position + forward, up=up)


class CameraRig:
    def __init__(self, views: dict[str, CameraView], primary: str = "external"):
        if primary not in views:
            primary = next(iter(views))
        self.views = dict(views)
        self.primary = primary

    @classmethod
    def from_config(cls, cfg) -> "CameraRig":
        views: dict[str, CameraView] = {}
        for name, body in cfg.views.items():
            intrinsics = kin.camera_intrinsics(body.width, body.height, body.fov_deg)
            if body.kind == "fixed":
                fixed = kin.look_at_pose(body.position, body.look_at)
                views[name] = CameraView(
                    name=name, kind=body.kind, width=body.width, height=body.height,
                    fov_deg=body.fov_deg, intrinsics=intrinsics,
                    position=np.asarray(body.position, dtype=float),
                    look_at=np.asarray(body.look_at, dtype=float),
                    fixed_pose=fixed,
                )
            else:
                views[name] = CameraView(
                    name=name, kind=body.kind, width=body.width, height=body.height,
                    fov_deg=body.fov_deg, intrinsics=intrinsics,
                    offset=np.asarray(body.offset, dtype=float),
                )
        return cls(views, primary=cfg.fusion.primary_view)

    def subset(self, names: Iterable[str]) -> "CameraRig":
        names = list(names)
        if not names:
            raise ValueError("a rig needs at least one view")
        return CameraRig({name: self.views[name] for name in names}, primary=names[0])

    def view(self, name: str) -> CameraView:
        return self.views[name]

    def pose(self, name: str, q: Sequence[float], geo: kin.Geometry) -> np.ndarray:
        return self.views[name].pose(q, geo)

    def intrinsics(self, name: str) -> np.ndarray:
        return self.views[name].intrinsics

    def ray(self, name: str, u: float, v: float, q: Sequence[float],
            geo: kin.Geometry) -> kin.Ray:
        pose = self.pose(name, q, geo)
        return kin.camera_ray(u, v, pose, self.views[name].intrinsics)


@dataclass(frozen=True)
class Observation:
    view: str
    u: float
    v: float
    conf: float = 1.0
    radius_px: float = 0.0
    area: float = 0.0
    depth_m: float | None = None

    @classmethod
    def from_detection(cls, view: str, detection, depth_m: float | None = None) -> "Observation":
        return cls(view=view, u=float(detection.u), v=float(detection.v),
                   conf=float(getattr(detection, "conf", 1.0)),
                   radius_px=float(getattr(detection, "radius", 0.0)),
                   area=float(getattr(detection, "area", 0.0)),
                   depth_m=depth_m)


@dataclass(frozen=True)
class FusedTarget:
    point: np.ndarray
    views: tuple[str, ...]
    residual: float
    baseline_deg: float
    range_source: str


CAMERA_PRIORITY = ("mast", "external", "tcp")


def pick_primary(views: Sequence[str], detections: dict[str, list]) -> str | None:
    """First priority view that actually sees a balloon. None if none see."""
    for name in CAMERA_PRIORITY:
        if name in views and detections.get(name):
            return name
    return None


def _fixed_views(rig: CameraRig, primary: str, cfg) -> list[str]:
    if cfg.fusion.mode == "single":
        return []
    if cfg.fusion.mode == "stereo":
        return [name for name, view in rig.views.items()
                if name != primary and view.kind == "fixed"]
    return [name for name in rig.views if name != primary]


def _associate(fused_point, observations: dict[str, list[Observation]], rig: CameraRig,
               q, geo: kin.Geometry) -> list[tuple[str, Observation]]:
    """Other-view observations whose rays pass near ``fused_point``."""
    used: list[tuple[str, Observation]] = []
    for name, items in observations.items():
        for obs in items:
            ray = rig.ray(name, obs.u, obs.v, q, geo)
            if kin.ray_distance(fused_point, *ray) < 0.10:
                used.append((name, obs))
                break
    return used


def estimate_target(primary: Observation, observations: dict[str, list[Observation]],
                    rig: CameraRig, geo: kin.Geometry, q: Sequence[float], cfg,
                    true_radius: float) -> FusedTarget | None:
    """Fuse the primary observation with other views, then fall back to range."""
    if primary.view not in rig.views:
        raise KeyError(f"unknown view {primary.view!r}")
    primary_ray = rig.ray(primary.view, primary.u, primary.v, q, geo)
    origin, direction = primary_ray
    if cfg.fusion.range_mode == "depth" and primary.depth_m is not None:
        depth = float(primary.depth_m)
        if cfg.fusion.depth_min_m <= depth <= cfg.fusion.depth_max_m:
            return FusedTarget(point=origin + depth * direction, views=(primary.view,),
                               residual=0.0, baseline_deg=0.0, range_source="depth")
    candidates: list[tuple[kin.Triangulation, Observation]] = []
    for name in _fixed_views(rig, primary.view, cfg):
        for other in observations.get(name, []):
            other_ray = rig.ray(name, other.u, other.v, q, geo)
            result = kin.triangulate([primary_ray, other_ray])
            if result.max_angle_deg < cfg.fusion.min_baseline_deg:
                continue
            if result.residual > 0.25:
                continue
            candidates.append((result, other))

    if candidates:
        # Associate by plausibility against the primary radius range, not
        # raw residual alone: wrong-balloon pairs can have tiny residual yet
        # land far off the primary ray. Score = distance from the primary
        # radius-range point (metres) + residual (metres).
        radius_range = kin.range_from_radius(rig.intrinsics(primary.view)[0, 0], true_radius, primary.radius_px)
        if radius_range is not None and np.isfinite(radius_range):
            expected = origin + direction * float(radius_range)
        else:
            expected = origin + direction * 1.0

        def _score(item):
            return float(np.linalg.norm(item[0].point - expected)) + item[0].residual

        best, best_other = min(candidates, key=_score)
        used = [(primary.view, primary), (best_other.view, best_other)]
        point = best.point
        # Extend with a third view when its ray also passes through the point.
        for name in _fixed_views(rig, primary.view, cfg):
            if name == best_other.view:
                continue
            for other in observations.get(name, []):
                ray = rig.ray(name, other.u, other.v, q, geo)
                if kin.ray_distance(point, *ray) < 0.10:
                    used.append((name, other))
                    break
        if len(used) > 2:
            rays = [rig.ray(name, obs.u, obs.v, q, geo) for name, obs in used]
            merged = kin.triangulate(rays)
            point = merged.point
        else:
            merged = best
        return FusedTarget(point=np.asarray(point, dtype=float),
                           views=tuple(name for name, _ in used),
                           residual=float(merged.residual),
                           baseline_deg=float(merged.max_angle_deg),
                           range_source="stereo")

    # Single view: depth camera first, then apparent radius, then the plane.
    origin, direction = primary_ray
    if cfg.fusion.range_mode in ("auto", "depth") and primary.depth_m is not None:
        depth = float(primary.depth_m)
        if cfg.fusion.depth_min_m <= depth <= cfg.fusion.depth_max_m:
            return FusedTarget(point=origin + depth * direction, views=(primary.view,),
                               residual=0.0, baseline_deg=0.0, range_source="depth")
    if cfg.fusion.range_mode == "depth":
        return None
    radius = None
    if cfg.fusion.range_mode in ("auto", "radius"):
        radius = kin.range_from_radius(rig.intrinsics(primary.view)[0, 0], true_radius, primary.radius_px)
    if radius is not None and 0.15 < radius < 8.0:
        return FusedTarget(point=origin + radius * direction, views=(primary.view,),
                           residual=0.0, baseline_deg=0.0, range_source="radius")
    if cfg.fusion.range_mode == "radius":
        return None
    hit = kin.intersect_plane(origin, direction, cfg.fusion.plane_x)
    if hit is None:
        return None
    _, point = hit
    return FusedTarget(point=point, views=(primary.view,), residual=0.0,
                       baseline_deg=0.0, range_source="plane")


def reprojection_error(target: FusedTarget, observation: Observation, rig: CameraRig,
                       geo: kin.Geometry, q: Sequence[float]) -> float:
    pose = rig.pose(observation.view, q, geo)
    u, v, depth = kin.project(target.point, pose, rig.intrinsics(observation.view))
    if depth <= 0 or not np.isfinite(u):
        return float("inf")
    return float(np.hypot(u - observation.u, v - observation.v))


def pairwise_baselines(rig: CameraRig, q: Sequence[float], geo: kin.Geometry) -> dict[tuple[str, str], float]:
    centres = {name: rig.pose(name, q, geo)[:3, 3] for name in rig.views}
    out: dict[tuple[str, str], float] = {}
    for a, b in combinations(centres, 2):
        if np.linalg.norm(centres[a] - centres[b]) < 1e-9:
            out[(a, b)] = 0.0
            continue
        directions = []
        for name in (a, b):
            # Baseline is measured as the angle subtended at a typical target.
            target = kin.forward([0.0, 0.0], geo)[0] + np.array([1.0, 0.0, 0.0])
            directions.append(kin.normalise(target - centres[name]))
        out[(a, b)] = float(np.rad2deg(kin.angular_error(*directions)))
    return out


def view_offset(rig: CameraRig, name: str, q: Sequence[float], geo: kin.Geometry,
                point: Sequence[float]) -> float:
    """Distance from a camera centre to a world point; 0 when unknown."""
    return float(np.linalg.norm(rig.pose(name, q, geo)[:3, 3] - np.asarray(point, dtype=float)))
