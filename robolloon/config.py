"""Typed configuration and validation.

The YAML file is the single source of truth for geometry, camera views,
detector settings, tracking, safety and simulation. Every value that changes a
result is validated here and recorded next to a run, so a report can be
reproduced from the config snapshot plus the seed.
"""

from __future__ import annotations

import pathlib
from dataclasses import asdict, dataclass
from typing import Any

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "environment" / "config.yaml"


class ConfigError(ValueError):
    """Raised when the configuration is missing or inconsistent."""


def _section(raw: dict, name: str) -> dict:
    value = raw.get(name)
    if not isinstance(value, dict):
        raise ConfigError(f"section {name!r} is missing or not a mapping")
    return value


def _num(value: Any, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be a number") from exc


def _int(value: Any, name: str) -> int:
    number = _num(value, name)
    if int(number) != number:
        raise ConfigError(f"{name} must be an integer")
    return int(number)


def _vec3(value: Any, name: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ConfigError(f"{name} must be a list of three numbers")
    return tuple(_num(v, name) for v in value)  # type: ignore[return-value]


@dataclass(frozen=True)
class FrameCfg:
    width: int
    height: int
    fov_deg: float
    fps_floor: float
    fps_target: float


@dataclass(frozen=True)
class ViewCfg:
    name: str
    enabled: bool
    kind: str
    width: int
    height: int
    fov_deg: float
    position: tuple[float, float, float] | None = None
    look_at: tuple[float, float, float] | None = None
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    depth_enabled: bool = False


@dataclass(frozen=True)
class FusionCfg:
    mode: str
    primary_view: str
    min_baseline_deg: float
    plane_x: float
    range_mode: str
    depth_min_m: float
    depth_max_m: float


@dataclass(frozen=True)
class CoppeliaCfg:
    host: str
    port: int
    scene: str
    executable: str
    motion_m: float
    motion_speed: float
    show_sensors: bool
    show_laser: bool
    sensor_size_m: float
    use_scene_sensors: bool
    adopt_scene_balloons: bool
    physics_engine: str
    punch_mps: float
    drag_tau_s: float
    gravity_mps2: float
    punch_every_s: float
    net_mass_g: float
    drag_cd: float
    flutter_hz: float
    flutter_amp: float
    vt_fall_mps: float
    punch_dir_deg: float
    punch_plane: str
    punch_at_s: float
    case_name: str


@dataclass(frozen=True)
class GimbalCfg:
    base: tuple[float, float, float]
    L1: float
    L2: float
    pan_limit_deg: float
    pitch_limit_deg: float
    max_rate_deg_s: float
    # Predictive aim + motion shaping (Phase 1/2 of the gimbal plan).
    # Code defaults are off: lead_s = 0 and accel_deg_s2 = 0 reproduce the old
    # deadbeat aim exactly. environment/config.yaml ships lead_s = 0.033
    # (validated default) with shaping still off; see the A/B note there.
    lead_s: float = 0.0
    accel_deg_s2: float = 0.0
    pos_gain_s: float = 25.0
    deadband_deg: float = 0.1
    jerk_deg_s3: float = 0.0
    # Joint-rate feedforward from the world velocity (shaper only). Off by
    # default: fastest-case A/B showed the noisy fused-point velocity feedforward
    # fights the position term and worsens truth error; the pixel spot
    # feedforward and the lead already carry the motion information.
    joint_ff: bool = False


@dataclass(frozen=True)
class DetectorCfg:
    mode: str
    model: str
    conf_enter: float
    conf_stay: float
    iou: float
    imgsz: int
    nms: bool
    rect: bool


@dataclass(frozen=True)
class TrackingCfg:
    window: int
    enter: int
    exit: int
    dwell_s: float
    alpha: float
    beta: float
    max_coast: int


@dataclass(frozen=True)
class SafetyCfg:
    watchdog_ms: int
    safe_cone_deg: float
    arming_ms: float
    arming_error_deg: float
    pop_dwell_s: float


@dataclass(frozen=True)
class SimCfg:
    scene_id: int
    seed: int
    balloons: int
    seconds: float
    balloon_radius: float


@dataclass(frozen=True)
class Config:
    project: dict
    frame: FrameCfg
    views: dict[str, ViewCfg]
    fusion: FusionCfg
    gimbal: GimbalCfg
    detector: DetectorCfg
    tracking: TrackingCfg
    safety: SafetyCfg
    sim: SimCfg
    coppelia: CoppeliaCfg
    source: str = "<memory>"

    def view(self, name: str) -> ViewCfg:
        try:
            return self.views[name]
        except KeyError as exc:
            raise ConfigError(f"unknown camera view {name!r}") from exc

    def enabled_views(self) -> list[str]:
        return [name for name, view in self.views.items() if view.enabled]

    def primary_view(self) -> str:
        return self.fusion.primary_view

    def to_dict(self) -> dict:
        out = {key: asdict(value) for key, value in {
            "frame": self.frame,
            "fusion": self.fusion,
            "gimbal": self.gimbal,
            "detector": self.detector,
            "tracking": self.tracking,
            "safety": self.safety,
            "sim": self.sim,
            "coppelia": self.coppelia,
        }.items()}
        out["project"] = dict(self.project)
        out["views"] = {name: asdict(view) for name, view in self.views.items()}
        out["source"] = self.source
        return out


def _parse_views(raw: dict) -> dict[str, ViewCfg]:
    views: dict[str, ViewCfg] = {}
    for name, body in raw.items():
        if not isinstance(body, dict):
            raise ConfigError(f"view {name!r} must be a mapping")
        kind = str(body.get("kind", "fixed"))
        if kind not in {"fixed", "tcp"}:
            raise ConfigError(f"view {name!r} has unknown kind {kind!r}")
        width = _int(body.get("width", 640), f"{name}.width")
        height = _int(body.get("height", 480), f"{name}.height")
        fov = _num(body.get("fov_deg", 60.0), f"{name}.fov_deg")
        if width <= 0 or height <= 0:
            raise ConfigError(f"view {name!r} has a non-positive size")
        if not 5.0 <= fov <= 170.0:
            raise ConfigError(f"view {name!r} has an implausible fov")
        position = body.get("position")
        look_at = body.get("look_at")
        if kind == "fixed":
            if position is None or look_at is None:
                raise ConfigError(f"fixed view {name!r} needs position and look_at")
            position = _vec3(position, f"{name}.position")
            look_at = _vec3(look_at, f"{name}.look_at")
        else:
            position = None if position is None else _vec3(position, f"{name}.position")
            look_at = None if look_at is None else _vec3(look_at, f"{name}.look_at")
        views[name] = ViewCfg(
            name=name,
            enabled=bool(body.get("enabled", True)),
            kind=kind,
            width=width,
            height=height,
            fov_deg=fov,
            position=position,
            look_at=look_at,
            offset=_vec3(body.get("offset", [0.0, 0.0, 0.0]), f"{name}.offset"),
            depth_enabled=bool(body.get("depth_enabled", False)),
        )
    if not views:
        raise ConfigError("at least one camera view is required")
    if not any(view.enabled for view in views.values()):
        raise ConfigError("at least one camera view must be enabled")
    return views


def validate(raw: dict) -> dict:
    """Validate the raw mapping and return it unchanged on success."""
    if not isinstance(raw, dict):
        raise ConfigError("configuration must be a mapping")

    frame = _section(raw, "frame")
    if _int(frame.get("width"), "frame.width") <= 0 or _int(frame.get("height"), "frame.height") <= 0:
        raise ConfigError("frame size must be positive")
    _num(frame.get("fov_deg"), "frame.fov_deg")
    if _num(frame.get("fps_floor"), "frame.fps_floor") <= 0:
        raise ConfigError("frame.fps_floor must be positive")

    detector = _section(raw, "detector")
    conf_enter = _num(detector.get("conf_enter"), "detector.conf_enter")
    conf_stay = _num(detector.get("conf_stay"), "detector.conf_stay")
    if not 0.0 < conf_enter <= 1.0 or not 0.0 <= conf_stay <= 1.0:
        raise ConfigError("detector confidence must lie in (0, 1]")
    if conf_stay > conf_enter:
        raise ConfigError("detector.conf_stay must be <= detector.conf_enter")
    iou = _num(detector.get("iou"), "detector.iou")
    if not 0.0 < iou <= 1.0:
        raise ConfigError("detector.iou must lie in (0, 1]")
    if _int(detector.get("imgsz"), "detector.imgsz") <= 0:
        raise ConfigError("detector.imgsz must be positive")

    tracking = _section(raw, "tracking")
    window = _int(tracking.get("window"), "tracking.window")
    enter = _int(tracking.get("enter"), "tracking.enter")
    leave = _int(tracking.get("exit"), "tracking.exit")
    if window <= 0 or not 0 <= leave <= enter <= window:
        raise ConfigError("tracking needs 0 <= exit <= enter <= window")
    for key in ("alpha", "beta"):
        value = _num(tracking.get(key), f"tracking.{key}")
        if not 0.0 <= value <= 1.0:
            raise ConfigError(f"tracking.{key} must lie in [0, 1]")
    if _num(tracking.get("dwell_s"), "tracking.dwell_s") < 0:
        raise ConfigError("tracking.dwell_s must be non-negative")

    safety = _section(raw, "safety")
    if _int(safety.get("watchdog_ms"), "safety.watchdog_ms") <= 0:
        raise ConfigError("safety.watchdog_ms must be positive")
    if _int(safety.get("safe_cone_deg"), "safety.safe_cone_deg") <= 0:
        raise ConfigError("safety.safe_cone_deg must be positive")

    gimbal = _section(raw, "gimbal")
    if _num(gimbal.get("L1"), "gimbal.L1") <= 0:
        raise ConfigError("gimbal.L1 must be positive")
    if _num(gimbal.get("L2"), "gimbal.L2") < 0:
        raise ConfigError("gimbal.L2 must be non-negative")
    if _num(gimbal.get("pan_limit_deg"), "gimbal.pan_limit_deg") <= 0:
        raise ConfigError("gimbal.pan_limit_deg must be positive")
    if _num(gimbal.get("pitch_limit_deg"), "gimbal.pitch_limit_deg") <= 0:
        raise ConfigError("gimbal.pitch_limit_deg must be positive")
    lead_s = _num(gimbal.get("lead_s", 0.0), "gimbal.lead_s")
    if not 0.0 <= lead_s <= 0.15:
        raise ConfigError("gimbal.lead_s must lie in [0, 0.15] seconds")
    if _num(gimbal.get("accel_deg_s2", 0.0), "gimbal.accel_deg_s2") < 0:
        raise ConfigError("gimbal.accel_deg_s2 must be non-negative (0 disables shaping)")
    if _num(gimbal.get("pos_gain_s", 25.0), "gimbal.pos_gain_s") <= 0:
        raise ConfigError("gimbal.pos_gain_s must be positive")
    if _num(gimbal.get("deadband_deg", 0.1), "gimbal.deadband_deg") < 0:
        raise ConfigError("gimbal.deadband_deg must be non-negative")
    if _num(gimbal.get("jerk_deg_s3", 0.0), "gimbal.jerk_deg_s3") < 0:
        raise ConfigError("gimbal.jerk_deg_s3 must be non-negative (0 disables jerk limiting)")
    if not isinstance(gimbal.get("joint_ff", False), bool):
        raise ConfigError("gimbal.joint_ff must be true or false")

    fusion = _section(raw, "fusion")
    if str(fusion.get("mode", "auto")) not in {"single", "stereo", "auto"}:
        raise ConfigError("fusion.mode must be single, stereo or auto")
    if str(fusion.get("range_mode", "auto")) not in {"auto", "depth", "radius", "plane"}:
        raise ConfigError("fusion.range_mode must be auto, depth, radius or plane")
    if _num(fusion.get("depth_min_m", 0.3), "fusion.depth_min_m") <= 0:
        raise ConfigError("fusion.depth_min_m must be positive")
    if _num(fusion.get("depth_max_m", 4.0), "fusion.depth_max_m") <= 0:
        raise ConfigError("fusion.depth_max_m must be positive")
    if _num(fusion.get("depth_max_m", 4.0), "fusion.depth_max_m") <= _num(fusion.get("depth_min_m", 0.3), "fusion.depth_min_m"):
        raise ConfigError("fusion.depth_max_m must exceed depth_min_m")
    if _num(fusion.get("plane_x"), "fusion.plane_x") <= 0:
        raise ConfigError("fusion.plane_x must be positive")
    if _num(fusion.get("min_baseline_deg"), "fusion.min_baseline_deg") <= 0:
        raise ConfigError("fusion.min_baseline_deg must be positive")

    views = _parse_views(_section(raw, "views"))
    primary = str(fusion.get("primary_view", "external"))
    if primary not in views:
        raise ConfigError(f"fusion.primary_view {primary!r} is not a configured view")

    coppelia = raw.get("coppelia", {})
    if not isinstance(coppelia, dict):
        raise ConfigError("section 'coppelia' is missing or not a mapping")
    if int(coppelia.get("port", 23000)) <= 0:
        raise ConfigError("coppelia.port must be positive")
    if _num(coppelia.get("motion_m", 0.08), "coppelia.motion_m") < 0:
        raise ConfigError("coppelia.motion_m must be non-negative")
    if _num(coppelia.get("sensor_size_m", 0.08), "coppelia.sensor_size_m") <= 0:
        raise ConfigError("coppelia.sensor_size_m must be positive")
    if not isinstance(coppelia.get("use_scene_sensors", True), bool):
        raise ConfigError("coppelia.use_scene_sensors must be true or false")
    if str(coppelia.get("physics_engine", "bullet283")) not in {
        "bullet278", "bullet283", "ode", "vortex", "newton", "mujoco"
    }:
        raise ConfigError("coppelia.physics_engine must be a known engine name")
    if _num(coppelia.get("drag_tau_s", 1.2), "coppelia.drag_tau_s") <= 0:
        raise ConfigError("coppelia.drag_tau_s must be positive")
    if _num(coppelia.get("punch_every_s", 4.0), "coppelia.punch_every_s") <= 0:
        raise ConfigError("coppelia.punch_every_s must be positive")
    if _num(coppelia.get("drag_cd", 0.50), "coppelia.drag_cd") <= 0:
        raise ConfigError("coppelia.drag_cd must be positive")
    if _num(coppelia.get("flutter_hz", 0.35), "coppelia.flutter_hz") < 0:
        raise ConfigError("coppelia.flutter_hz must be non-negative")
    if _num(coppelia.get("flutter_amp", 0.08), "coppelia.flutter_amp") < 0:
        raise ConfigError("coppelia.flutter_amp must be non-negative")
    if _num(coppelia.get("vt_fall_mps", 0.07), "coppelia.vt_fall_mps") < 0:
        raise ConfigError("coppelia.vt_fall_mps must be non-negative")
    if str(coppelia.get("punch_plane", "forward")) not in {"forward", "side"}:
        raise ConfigError("coppelia.punch_plane must be forward or side")
    if str(coppelia.get("case_name", "static")) not in {
        "static", "slow", "normal", "fast", "fastest", "punch"
    }:
        raise ConfigError("coppelia.case_name must be static/slow/normal/fast/fastest/punch")

    sim = _section(raw, "sim")
    if _int(sim.get("balloons"), "sim.balloons") < 1:
        raise ConfigError("sim.balloons must be at least 1")
    if _num(sim.get("balloon_radius"), "sim.balloon_radius") <= 0:
        raise ConfigError("sim.balloon_radius must be positive")
    return raw


def from_dict(raw: dict, source: str = "<memory>") -> Config:
    raw = validate(raw)

    frame = raw["frame"]
    fusion = raw["fusion"]
    gimbal = raw["gimbal"]
    detector = raw["detector"]
    tracking = raw["tracking"]
    safety = raw["safety"]
    sim = raw["sim"]

    fusion_cfg = _section(raw, "fusion")
    coppelia = raw.get("coppelia", {})
    return Config(
        project=dict(raw.get("project", {})),
        frame=FrameCfg(
            width=_int(frame["width"], "frame.width"),
            height=_int(frame["height"], "frame.height"),
            fov_deg=_num(frame["fov_deg"], "frame.fov_deg"),
            fps_floor=_num(frame["fps_floor"], "frame.fps_floor"),
            fps_target=_num(frame.get("fps_target", 30), "frame.fps_target"),
        ),
        views=_parse_views(raw["views"]),
        fusion=FusionCfg(
            mode=str(fusion.get("mode", "auto")),
            primary_view=str(fusion.get("primary_view", "external")),
            min_baseline_deg=_num(fusion["min_baseline_deg"], "fusion.min_baseline_deg"),
            plane_x=_num(fusion["plane_x"], "fusion.plane_x"),
            range_mode=str(fusion.get("range_mode", "auto")),
            depth_min_m=_num(fusion.get("depth_min_m", 0.3), "fusion.depth_min_m"),
            depth_max_m=_num(fusion.get("depth_max_m", 4.0), "fusion.depth_max_m"),
        ),
        gimbal=GimbalCfg(
            base=_vec3(gimbal.get("base", [0, 0, 0]), "gimbal.base"),
            L1=_num(gimbal["L1"], "gimbal.L1"),
            L2=_num(gimbal["L2"], "gimbal.L2"),
            pan_limit_deg=_num(gimbal["pan_limit_deg"], "gimbal.pan_limit_deg"),
            pitch_limit_deg=_num(gimbal["pitch_limit_deg"], "gimbal.pitch_limit_deg"),
            max_rate_deg_s=_num(gimbal.get("max_rate_deg_s", 240), "gimbal.max_rate_deg_s"),
            lead_s=_num(gimbal.get("lead_s", 0.0), "gimbal.lead_s"),
            accel_deg_s2=_num(gimbal.get("accel_deg_s2", 0.0), "gimbal.accel_deg_s2"),
            pos_gain_s=_num(gimbal.get("pos_gain_s", 25.0), "gimbal.pos_gain_s"),
            deadband_deg=_num(gimbal.get("deadband_deg", 0.1), "gimbal.deadband_deg"),
            jerk_deg_s3=_num(gimbal.get("jerk_deg_s3", 0.0), "gimbal.jerk_deg_s3"),
            joint_ff=bool(gimbal.get("joint_ff", False)),
        ),
        detector=DetectorCfg(
            mode=str(detector.get("mode", "hsv")),
            model=str(detector.get("model", "yolo26n.pt")),
            conf_enter=_num(detector["conf_enter"], "detector.conf_enter"),
            conf_stay=_num(detector["conf_stay"], "detector.conf_stay"),
            iou=_num(detector["iou"], "detector.iou"),
            imgsz=_int(detector["imgsz"], "detector.imgsz"),
            nms=bool(detector.get("nms", True)),
            rect=bool(detector.get("rect", False)),
        ),
        tracking=TrackingCfg(
            window=_int(tracking["window"], "tracking.window"),
            enter=_int(tracking["enter"], "tracking.enter"),
            exit=_int(tracking["exit"], "tracking.exit"),
            dwell_s=_num(tracking["dwell_s"], "tracking.dwell_s"),
            alpha=_num(tracking["alpha"], "tracking.alpha"),
            beta=_num(tracking["beta"], "tracking.beta"),
            max_coast=_int(tracking.get("max_coast", 5), "tracking.max_coast"),
        ),
        safety=SafetyCfg(
            watchdog_ms=_int(safety["watchdog_ms"], "safety.watchdog_ms"),
            safe_cone_deg=_num(safety["safe_cone_deg"], "safety.safe_cone_deg"),
            arming_ms=_num(safety.get("arming_ms", 700), "safety.arming_ms"),
            arming_error_deg=_num(safety.get("arming_error_deg", 2.0), "safety.arming_error_deg"),
            pop_dwell_s=_num(safety.get("pop_dwell_s", 0.5), "safety.pop_dwell_s"),
        ),
        sim=SimCfg(
            scene_id=_int(sim.get("scene_id", 0), "sim.scene_id"),
            seed=_int(sim.get("seed", 7), "sim.seed"),
            balloons=_int(sim["balloons"], "sim.balloons"),
            seconds=_num(sim.get("seconds", 20), "sim.seconds"),
            balloon_radius=_num(sim["balloon_radius"], "sim.balloon_radius"),
        ),
        coppelia=CoppeliaCfg(
            host=str(coppelia.get("host", "localhost")),
            port=_int(coppelia.get("port", 23000), "coppelia.port"),
            scene=str(coppelia.get("scene", "environment/robolloon_scene.ttt")),
            executable=str(coppelia.get("executable", r"C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu\coppeliaSim.exe")),
            motion_m=_num(coppelia.get("motion_m", 0.08), "coppelia.motion_m"),
            motion_speed=_num(coppelia.get("motion_speed", 30.0), "coppelia.motion_speed"),
            show_sensors=bool(coppelia.get("show_sensors", True)),
            show_laser=bool(coppelia.get("show_laser", True)),
            sensor_size_m=_num(coppelia.get("sensor_size_m", 0.08), "coppelia.sensor_size_m"),
            use_scene_sensors=bool(coppelia.get("use_scene_sensors", True)),
            adopt_scene_balloons=bool(coppelia.get("adopt_scene_balloons", True)),
            physics_engine=str(coppelia.get("physics_engine", "bullet283")),
            punch_mps=_num(coppelia.get("punch_mps", 0.0), "coppelia.punch_mps"),
            drag_tau_s=_num(coppelia.get("drag_tau_s", 1.2), "coppelia.drag_tau_s"),
            gravity_mps2=_num(coppelia.get("gravity_mps2", 0.0), "coppelia.gravity_mps2"),
            punch_every_s=_num(coppelia.get("punch_every_s", 4.0), "coppelia.punch_every_s"),
            net_mass_g=_num(coppelia.get("net_mass_g", 1.0), "coppelia.net_mass_g"),
            drag_cd=_num(coppelia.get("drag_cd", 0.50), "coppelia.drag_cd"),
            flutter_hz=_num(coppelia.get("flutter_hz", 0.35), "coppelia.flutter_hz"),
            flutter_amp=_num(coppelia.get("flutter_amp", 0.08), "coppelia.flutter_amp"),
            vt_fall_mps=_num(coppelia.get("vt_fall_mps", 0.07), "coppelia.vt_fall_mps"),
            punch_dir_deg=_num(coppelia.get("punch_dir_deg", 0.0), "coppelia.punch_dir_deg"),
            punch_plane=str(coppelia.get("punch_plane", "forward")),
            punch_at_s=_num(coppelia.get("punch_at_s", 0.5), "coppelia.punch_at_s"),
            case_name=str(coppelia.get("case_name", "static")),
        ),
        source=source,
    )


def load(path: str | pathlib.Path = DEFAULT_PATH) -> Config:
    path = pathlib.Path(path)
    if not path.is_file():
        raise ConfigError(f"configuration file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    return from_dict(raw or {}, source=str(path))


def snapshot(cfg: Config) -> dict:
    """Return a JSON-serialisable snapshot for run records."""
    return cfg.to_dict()
