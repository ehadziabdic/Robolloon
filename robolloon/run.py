"""End-to-end runner.

One synchronous loop: read the enabled views, detect, fuse, track, aim, gate the
laser, confirm the spot, pop the balloon, log one row. The same function runs on
the synthetic scene, Webots and MuJoCo because it only sees the four device
interfaces.

Run the synthetic backend:

    python -m robolloon.run --seconds 8 --views external,mast --fusion auto
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robolloon import cameras, config, detect, devices, evaluate, gimbal, kinematics as kin
from robolloon import laser, logging, scene as scene_module, track


def build_detector(cfg, mode: str = "hsv"):
    if mode == "hsv":
        return lambda frame: detect.detect_balloons(frame)
    if mode == "yolo":
        model = detect.load_model(cfg.detector.model)
        return lambda frame: detect.detect(frame, "yolo", model,
                                           conf=cfg.detector.conf_stay,
                                           iou=cfg.detector.iou,
                                           imgsz=cfg.detector.imgsz,
                                           nms=cfg.detector.nms,
                                           rect=cfg.detector.rect)
    raise ValueError(f"unknown detector mode {mode!r}")


def _detections_json(detections) -> str:
    return json.dumps(
        [{"u": round(d.u, 2), "v": round(d.v, 2), "r": round(d.radius, 2),
          "c": round(d.conf, 3)} for d in detections],
        separators=(",", ":"),
    )


def _box_json(box: dict | None) -> str:
    if not box:
        return ""
    return json.dumps(
        {"id": box["id"], "u": round(box["u"], 2), "v": round(box["v"], 2),
         "w": round(box["w"], 2), "h": round(box["h"], 2)},
        separators=(",", ":"),
    )


def _match_box(boxes: list[dict], detection) -> dict | None:
    if detection is None or not boxes:
        return None
    best = min(boxes, key=lambda box: np.hypot(box["u"] - detection.u, box["v"] - detection.v))
    distance = float(np.hypot(best["u"] - detection.u, best["v"] - detection.v))
    if distance > max(12.0, 0.75 * float(best["radius_px"])):
        return None
    return best


def run_loop(source, gimbal_device, alert, rig: cameras.CameraRig,
             geo: kin.Geometry, cfg, frames: int, dt: float, views: list[str],
             primary: str, detector, logger=None, scene_id: int = 0,
             switch_on: bool = True, link_alive: bool = True,
             show: bool = False, frame_filter=None,
             drop_schedule: set[int] | None = None) -> tuple[list[dict], dict]:
    stats = {"frames": 0, "pops": 0, "hits": 0, "arm_frames": 0,
             "lock_frames": 0, "lock_events": 0, "wall_s": 0.0, "dropped": 0}
    rows: list[dict] = []
    stabiliser = track.Stabiliser.from_config(cfg)
    tracker = track.Tracker.from_config(cfg)
    controller = gimbal.GimbalController(gimbal_device, geo, cfg, rig, primary)
    from robolloon import safety as safety_module

    gate = safety_module.SafetyGate(cfg)
    pop_tracker = laser.PopTracker(cfg.safety.pop_dwell_s)
    corrector = laser.SpotCorrector()
    scanner = track.ScanPolicy(geo.pan_limit, geo.pitch_limit)
    scan_timer = 0.0
    last_beam = None
    armed_previous = False
    selected_id: int | None = None
    camera_kind = rig.view(primary).kind
    last_state = track.SEARCHING
    start = time.perf_counter()

    for frame_idx in range(int(frames)):
        t0 = time.perf_counter()
        if last_beam is not None and armed_previous and hasattr(source, "set_shot"):
            source.set_shot(*last_beam)
        elif hasattr(source, "clear_shot"):
            source.clear_shot()

        frames_by_view = {}
        for name in views:
            frame = source.read(name)
            if frame_filter is not None:
                frame = frame_filter(frame, frame_idx, name)
            frames_by_view[name] = frame
        t1 = time.perf_counter()

        dropped = int(bool(drop_schedule and frame_idx in drop_schedule))
        if dropped:
            detections = {name: [] for name in views}
        else:
            detections = {name: detector(frames_by_view[name]) for name in views}
        primary_detections = detections[primary]
        boxes = source.boxes(primary) if hasattr(source, "boxes") else []
        detection_matched = any(
            abs(detection.u - box["u"]) <= box["w"] / 2.0
            and abs(detection.v - box["v"]) <= box["h"] / 2.0
            for detection in primary_detections
            for box in boxes
        )
        t2 = time.perf_counter()

        controller.q = np.array(gimbal_device.state(), dtype=float)
        prediction = tracker.predict(dt)
        chosen = track.select_target(primary_detections, prediction)
        state = stabiliser.update(primary_detections, dt)

        observations = {
            name: [cameras.Observation.from_detection(name, d) for d in detections[name]]
            for name in views
        }
        fused = None
        if chosen is not None:
            fused = cameras.estimate_target(
                cameras.Observation.from_detection(primary, chosen), observations,
                rig, geo, controller.q, cfg, cfg.sim.balloon_radius,
            )

        if fused is not None:
            tracker.update(chosen.u, chosen.v, dt)
            target_point = fused.point
        else:
            if tracker.alive:
                tracker.miss(dt)
            target_point = None

        boxes = source.boxes(primary) if hasattr(source, "boxes") else []
        target_box = _match_box(boxes, chosen)

        pixel_rate = None
        spot = None
        spot_error = (float("nan"), float("nan"))
        if state == track.LOCKED and target_box is not None:
            spot = laser.detect_spot(
                frames_by_view[primary],
                roi=(
                    int(target_box["u"] - 3.0 * target_box["radius_px"]),
                    int(target_box["v"] - 3.0 * target_box["radius_px"]),
                    int(target_box["u"] + 3.0 * target_box["radius_px"]),
                    int(target_box["v"] + 3.0 * target_box["radius_px"]),
                ),
            )
            if spot is not None:
                spot_error = laser.spot_offset(spot, target_box)
                if armed_previous:
                    pixel_rate = -corrector.update(spot_error, dt)

        if target_point is not None:
            controller.aim(target_point, dt, pixel_rate=pixel_rate, distance=2.0)
            scan_timer = 0.0
        elif camera_kind == "tcp":
            if scan_timer <= 0.0 or scan_timer >= 0.6:
                controller.move_to(*scanner.next(), dt=dt)
                scan_timer = 0.0
            else:
                controller.hold()
            scan_timer += dt
        else:
            controller.hold()
        t3 = time.perf_counter()

        step = getattr(gimbal_device, "step", None)
        if step is not None:
            step(dt)
        q_achieved = np.array(gimbal_device.state(), dtype=float)
        t4 = time.perf_counter()

        origin, direction = kin.forward(q_achieved, geo)
        hit_id = source.shot_hit(origin, direction) if hasattr(source, "shot_hit") else None
        if isinstance(hit_id, str):
            hit_id = None
        pointing_deg = (
            laser.pointing_error_deg(target_box["center"], q_achieved, geo)
            if target_box is not None else float("nan")
        )
        armed, reason = gate.update(
            stable=(state == track.LOCKED),
            direction=direction,
            error_deg=pointing_deg,
            switch_on=switch_on,
            link_alive=link_alive,
            dt=dt,
        )
        confirmed = bool(
            armed and spot is not None and target_box is not None and hit_id is not None
            and int(hit_id) == int(target_box["id"])
            and abs(spot_error[0]) <= 0.75 * target_box["radius_px"]
            and abs(spot_error[1]) <= 0.75 * target_box["radius_px"]
        )
        popped = False
        if confirmed:
            popped = pop_tracker.update(int(target_box["id"]), True, dt)
            if popped and hasattr(source, "pop"):
                source.pop(int(target_box["id"]))
        else:
            pop_tracker.reset()
        t5 = time.perf_counter()

        if target_box is not None:
            gt_yaw, gt_pitch = np.rad2deg(kin.inverse(target_box["center"], geo))
        else:
            gt_yaw, gt_pitch = (float("nan"), float("nan"))

        row = {
            "frame_idx": frame_idx,
            "scene_id": scene_id,
            "view": primary,
            "fusion": cfg.fusion.mode,
            "t_monotonic_s": t0 - start,
            "t_sim_s": frame_idx * dt,
            "det_count": len(primary_detections),
            "det_json": _detections_json(primary_detections),
            "filt_u": float(tracker.position[0]) if tracker.position is not None else float("nan"),
            "filt_v": float(tracker.position[1]) if tracker.position is not None else float("nan"),
            "lock_state": state,
            "laser_armed": int(armed),
            "hit": int(confirmed),
            "popped": int(popped),
            "cmd_yaw": float(np.rad2deg(q_achieved[0])),
            "cmd_pitch": float(np.rad2deg(q_achieved[1])),
            "gt_yaw": float(gt_yaw),
            "gt_pitch": float(gt_pitch),
            "gt_box_json": _box_json(target_box),
            "gt_count": len(boxes),
            "det_match": int(detection_matched),
            "spot_u": float(spot.u) if spot is not None else float("nan"),
            "spot_v": float(spot.v) if spot is not None else float("nan"),
            "spot_err_px": float(np.hypot(*spot_error)) if spot is not None else float("nan"),
            "point_err_deg": float(pointing_deg),
            "lat_capture_ms": (t1 - t0) * 1e3,
            "lat_inference_ms": (t2 - t1) * 1e3,
            "lat_filter_ms": (t3 - t2) * 1e3,
            "lat_command_ms": (t4 - t3) * 1e3,
            "lat_slew_ms": (t5 - t4) * 1e3,
            "lat_total_ms": (t5 - t0) * 1e3,
            "dropped": dropped,
        }
        rows.append(row)
        if logger is not None:
            logger.write(row)

        stats["frames"] += 1
        stats["pops"] += int(popped)
        stats["hits"] += int(confirmed)
        stats["arm_frames"] += int(armed)
        stats["lock_frames"] += int(state == track.LOCKED)
        stats["dropped"] += dropped
        if state == track.LOCKED and last_state != track.LOCKED:
            stats["lock_events"] += 1
        last_state = state
        armed_previous = armed
        last_beam = (origin, direction) if armed else None

        if hasattr(source, "advance"):
            source.advance(dt)
        alert.set(state == track.LOCKED, armed)
        if show:
            _show(frames_by_view[primary], state, armed)

    stats["wall_s"] = time.perf_counter() - start
    return rows, stats


def _show(frame: np.ndarray, state: str, armed: bool) -> None:
    try:
        import cv2

        canvas = frame.copy()
        cv2.putText(canvas, f"{state} {'ARMED' if armed else 'safe'}", (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Robolloon", canvas)
        cv2.waitKey(1)
    except Exception:
        return None


def run_synthetic(cfg, views: list[str], fusion_mode: str, primary: str,
                  seconds: float, scene_id: int, seed: int, detector_mode: str = "hsv",
                  log_path: str | None = None, show: bool = False,
                  motion: float = 0.03, log_meta: dict | None = None,
                  balloons: int | None = None, frame_filter=None,
                  drop_schedule: set[int] | None = None) -> tuple[list[dict], dict]:
    from robolloon import devices as devices_module
    from robolloon import capture as capture_module

    SyntheticSource = capture_module.SyntheticSource

    geo = kin.Geometry.from_config(cfg.gimbal)
    rig = cameras.CameraRig.from_config(cfg).subset(views)
    rig.primary = primary
    scene = scene_module.make_scene(cfg, seed=seed, scene_id=scene_id, motion=motion,
                                    balloons=balloons)
    gimbal_device = devices_module.SimulatedGimbal(
        max_rate=np.deg2rad(cfg.gimbal.max_rate_deg_s), tau=0.05
    )
    source = SyntheticSource(scene, rig, geo, gimbal_device, views)
    fusion_cfg = dataclasses.replace(cfg.fusion, mode=fusion_mode, primary_view=primary)
    cfg = dataclasses.replace(cfg, fusion=fusion_cfg)
    detector = build_detector(cfg, detector_mode)
    logger = None
    if log_path:
        logger = logging.FrameLogger(log_path)
        if log_meta:
            logging.write_run_meta(pathlib.Path(log_path).with_suffix(".json"),
                                       {**log_meta, "config": cfg.to_dict(),
                                        "views": views, "fusion": fusion_mode,
                                        "scene_id": scene_id, "seed": seed})
    try:
        rows, stats = run_loop(
            source, gimbal_device, devices_module.FakeAlertSink(), rig, geo, cfg,
            int(round(seconds * 30)), 1.0 / 30.0, views, primary, detector,
            logger=logger, scene_id=scene_id, show=show,
            frame_filter=frame_filter, drop_schedule=drop_schedule,
        )
    finally:
        if logger is not None:
            logger.close()
    stats["presented"] = len(scene.balloons)
    stats["metrics"] = evaluate.metrics_from_rows(rows)
    stats["metrics"]["pop_rate"] = stats["pops"] / max(len(scene.balloons), 1)
    return rows, stats


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Robolloon end-to-end simulation")
    parser.add_argument("--backend", default="synthetic", choices=("synthetic", "webots"))
    parser.add_argument("--config", default=str(config.DEFAULT_PATH))
    parser.add_argument("--view", default="external")
    parser.add_argument("--views", default=None, help="comma separated view list")
    parser.add_argument("--fusion", default=None, choices=("single", "stereo", "auto"))
    parser.add_argument("--primary", default=None)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--scene", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--detector", default="hsv", choices=("hsv", "yolo"))
    parser.add_argument("--log", default=None)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--motion", type=float, default=0.03)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = config.load(args.config)
    views = [name.strip() for name in args.views.split(",")] if args.views else [args.view]
    primary = args.primary or views[0]
    fusion_mode = args.fusion or cfg.fusion.mode
    seed = cfg.sim.seed if args.seed is None else args.seed
    if args.backend != "synthetic":
        raise SystemExit(
            f"backend {args.backend!r} must run inside the simulator controller; "
            "see README.md and notebooks/camera_test.ipynb"
        )
    rows, stats = run_synthetic(
        cfg, views, fusion_mode, primary, args.seconds, args.scene, seed,
        args.detector, args.log, args.show, args.motion,
        log_meta={"backend": "synthetic"},
    )
    print(json.dumps(stats["metrics"], indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
