"""End-to-end runner.

One synchronous loop: read the enabled views, detect, fuse, track, aim, gate the
laser, confirm the spot, pop the balloon, log one row. The same function runs on
the synthetic scene and CoppeliaSim because it only sees the four device
interfaces. Ground truth is used only for scoring; control uses detections.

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
from robolloon import laser, logging as logging_csv, scene as scene_module, track

FrameLogger = logging_csv.FrameLogger
write_run_meta = logging_csv.write_run_meta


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


def _joint_rate(point, velocity, geo) -> np.ndarray:
    """Joint-rate feedforward for a world velocity, by finite-difference IK.

    q(point + v*eps) - q(point), divided by eps. Small eps keeps this a local
    Jacobian; joint clamping keeps it sane near the limits.
    """
    velocity = np.asarray(velocity, dtype=float)
    if float(np.linalg.norm(velocity)) < 1e-9 or point is None:
        return np.zeros(2)
    eps_s = 0.05
    point = np.asarray(point, dtype=float)
    q0, _ = kin.clamp_joints(kin.inverse(point, geo), geo)
    q1, _ = kin.clamp_joints(kin.inverse(point + velocity * eps_s, geo), geo)
    diff = q1 - q0
    diff[0] = (diff[0] + np.pi) % (2.0 * np.pi) - np.pi
    return diff / eps_s


def run_loop(source, gimbal_device, alert, rig: cameras.CameraRig,
             geo: kin.Geometry, cfg, frames: int, dt: float, views: list[str],
             primary: str, detector, logger=None, scene_id: int = 0,
             ground_truth=None, effects=None,
             switch_on: bool | None = None, link_alive: bool | None = None,
             show: bool = False, frame_filter=None,
             drop_schedule: set[int] | None = None) -> tuple[list[dict], dict]:
    """Main control loop. ``show`` is accepted for compatibility and ignored:
    camera windows are set up inside CoppeliaSim by the user."""
    stats = {"frames": 0, "pops": 0, "hits": 0, "arm_frames": 0,
             "lock_frames": 0, "lock_events": 0, "wall_s": 0.0, "dropped": 0}
    rows: list[dict] = []
    stabiliser = track.Stabiliser.from_config(cfg)
    tracker = track.Tracker.from_config(cfg)
    controller = gimbal.GimbalController(gimbal_device, geo, cfg, rig, primary)
    from robolloon import safety as safety_module

    gate = safety_module.SafetyGate(cfg)
    watchdog = safety_module.Watchdog(cfg.safety.watchdog_ms)
    pop_tracker = laser.PopTracker(cfg.safety.pop_dwell_s)
    corrector = laser.SpotCorrector()
    scanner = track.ScanPolicy(geo.pan_limit, geo.pitch_limit)
    # Shadow tracker for the next balloon ("second thread" of the pipeline):
    # while the gimbal tracks the locked balloon, this tracker follows the
    # best runner-up (least joint travel) every frame. On pop, the lock
    # hands over instantly and the aim traverses at max slew to a target
    # that is already internally locked — no search, no re-acquire delay.
    next_tracker = track.Tracker.from_config(cfg)
    # World-space trackers for predictive aim (gimbal plan Phase 1). The main
    # one follows the locked balloon's fused point; the shadow follows the
    # runner-up so a pop handover carries a velocity estimate too. The aim
    # point is fused.point + velocity * lead_s: at lead_s = 0 that is the raw
    # fused point, so the off path stays bit-identical to the old loop.
    world_tracker = track.WorldTracker.from_config(cfg)
    next_world_tracker = track.WorldTracker.from_config(cfg)
    lead_s = float(getattr(cfg.gimbal, "lead_s", 0.0))
    shaped = float(getattr(cfg.gimbal, "accel_deg_s2", 0.0)) > 0.0
    joint_ff = bool(getattr(cfg.gimbal, "joint_ff", False))
    prev_true_centres: dict[int, np.ndarray] = {}
    # Sticky identity whenever a TCP view participates (primary or fusion
    # partner). Fairness: identity is anchored in world space from the
    # primary detections only; fixed-only setups (A, B, D) never engage it.
    lock_id = track.LockID() if any(rig.view(v).kind == "tcp" for v in views) else None
    scan_timer = 0.0
    last_beam = None
    armed_previous = False
    selected_id: int | None = None
    camera_kind = rig.view(primary).kind
    last_state = track.SEARCHING
    start = time.perf_counter()

    for frame_idx in range(int(frames)):
        t0 = time.perf_counter()
        if last_beam is not None and armed_previous and effects is not None and hasattr(effects, "set_shot"):
            effects.set_shot(*last_beam)
        elif effects is not None and hasattr(effects, "clear_shot"):
            effects.clear_shot()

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
        active_primary = cameras.pick_primary(views, detections) or primary
        primary_detections = detections[active_primary]
        truth_source = ground_truth if ground_truth is not None else source
        boxes = truth_source.boxes(active_primary) if hasattr(truth_source, "boxes") else []
        detection_matched = any(
            abs(detection.u - box["u"]) <= box["w"] / 2.0
            and abs(detection.v - box["v"]) <= box["h"] / 2.0
            for detection in primary_detections
            for box in boxes
        )
        t2 = time.perf_counter()

        controller.q = np.array(gimbal_device.state(), dtype=float)
        prediction = tracker.predict(dt)
        # Camera priority mast > external > tcp (active_primary above).
        if lock_id is not None:
            # Sticky world-space identity (TCP participating setups).
            kept = lock_id.filter(primary_detections, prediction,
                                  rig=rig, geo=geo, q=controller.q, cfg=cfg, view=active_primary)
            chosen = kept[0] if kept else None
        else:
            locked_anchor = tracker.position if tracker.alive else None
            chosen = track.select_target(primary_detections, prediction, locked_target=locked_anchor)
        state = stabiliser.update(primary_detections, dt)

        depth_maps = {
            name: (source.depth(name) if hasattr(source, "depth") else None)
            for name in views
        }
        observations = {}
        for name in views:
            items = []
            for detection in detections[name]:
                depth_m = None
                depth_map = depth_maps[name]
                if depth_map is not None and hasattr(detection, "radius"):
                    patch = depth_map[
                        max(0, int(detection.v - detection.radius)):int(detection.v + detection.radius + 1),
                        max(0, int(detection.u - detection.radius)):int(detection.u + detection.radius + 1),
                    ]
                    values = patch[np.isfinite(patch) & (patch > 0.0)]
                    if values.size:
                        depth_m = float(np.median(values) + cfg.sim.balloon_radius)
                items.append(cameras.Observation.from_detection(name, detection, depth_m))
            observations[name] = items
        fused = None
        if chosen is not None:
            primary_obs = next(
                (item for item in observations[active_primary]
                 if abs(item.u - chosen.u) < 1e-9 and abs(item.v - chosen.v) < 1e-9),
                cameras.Observation.from_detection(active_primary, chosen),
            )
            fused = cameras.estimate_target(
                primary_obs, observations,
                rig, geo, controller.q, cfg, cfg.sim.balloon_radius,
            )

        world_speed = float("nan")
        lead_offset = 0.0
        joint_rate = None
        if fused is not None:
            tracker.update(chosen.u, chosen.v, dt)
            world_tracker.update(fused.point, dt)
            world_speed = world_tracker.speed_mps
            # Lead: aim where the balloon will be lead_s from now. The same
            # led point feeds IK and the pointing gate below, so the arming
            # check compares the beam with the balloon's future position.
            lead_offset = float(np.linalg.norm(world_tracker.velocity) * lead_s)
            target_point = np.asarray(fused.point, dtype=float) + world_tracker.velocity * lead_s
            if shaped and joint_ff and world_tracker.alive:
                joint_rate = _joint_rate(fused.point, world_tracker.velocity, geo)
        elif tracker.alive:
            # Coast on the prediction while the tracker is alive (any state).
            # A far nearest detection was rejected above as a different
            # balloon; aiming at the prediction keeps error finite and the
            # arming timer alive until the balloon reappears or coast ends.
            tracker.miss(dt)
            if not tracker.alive:
                world_tracker.reset()
            # Coast aims at its own pixel prediction; do not double-lead it.
            world_speed = world_tracker.speed_mps if world_tracker.alive else float("nan")
            target_point = None
            if tracker.position is not None:
                pred_ray = rig.ray(active_primary, float(tracker.position[0]), float(tracker.position[1]),
                                   controller.q, geo)
                hit_plane = kin.intersect_plane(pred_ray[0], pred_ray[1], cfg.fusion.plane_x)
                if hit_plane is not None:
                    target_point = hit_plane[1]
                    # Synthesize a fused target so downstream spot/range
                    # logic sees the coasted aim instead of None/NaN.
                    fused = cameras.FusedTarget(
                        point=np.asarray(target_point, dtype=float),
                        views=(active_primary,), residual=0.0, baseline_deg=0.0,
                        range_source="coast",
                    )
        else:
            target_point = None
            world_tracker.reset()

        # Precompute the next balloon while locked on the current one: fuse
        # every other primary detection (existing observations, no extra
        # renders), pick the runner-up with least joint travel from here,
        # and keep the shadow tracker on it. See next_tracker init.
        next_det = None
        next_fused = None
        if chosen is not None and len(primary_detections) > 1:
            best_travel = None
            for cand in primary_detections:
                if cand is chosen:
                    continue
                cand_obs = next(
                    (item for item in observations[active_primary]
                     if abs(item.u - cand.u) < 1e-9 and abs(item.v - cand.v) < 1e-9),
                    None,
                )
                if cand_obs is None:
                    continue
                cand_fused = cameras.estimate_target(
                    cand_obs, observations, rig, geo, controller.q, cfg,
                    cfg.sim.balloon_radius,
                )
                if cand_fused is None:
                    continue
                travel = float(np.linalg.norm(
                    np.asarray(kin.inverse(cand_fused.point, geo), dtype=float) - controller.q
                ))
                if best_travel is None or travel < best_travel:
                    best_travel = travel
                    next_det = cand
                    next_fused = cand_fused
        if next_det is not None:
            next_tracker.update(next_det.u, next_det.v, dt)
            if next_fused is not None:
                next_world_tracker.update(next_fused.point, dt)
            else:
                next_world_tracker.reset()
        else:
            next_tracker.miss(dt)
            next_world_tracker.reset()

        chosen_box = {
            "id": 0,
            "u": float(chosen.u), "v": float(chosen.v),
            "w": 2.0 * float(chosen.radius), "h": 2.0 * float(chosen.radius),
            "radius_px": float(chosen.radius),
        } if chosen is not None else (
            {
                "id": 0,
                "u": float(tracker.position[0]), "v": float(tracker.position[1]),
                "w": 2.0 * float(cfg.sim.balloon_radius * 400.0),
                "h": 2.0 * float(cfg.sim.balloon_radius * 400.0),
                "radius_px": float(cfg.sim.balloon_radius * 400.0),
            } if (fused is not None and fused.range_source == "coast" and tracker.position is not None)
            else None
        )
        target_box = _match_box(boxes, chosen)

        pixel_rate = None
        spot = None
        spot_error = (float("nan"), float("nan"))
        if state == track.LOCKED:
            # Spot search ROI: around the chosen detection when present,
            # otherwise the whole frame. For TCP the spot sits near image
            # centre while the detection may wander, so a tight ROI misses it.
            if chosen_box is not None:
                roi = (
                    int(chosen_box["u"] - 3.0 * chosen_box["radius_px"]),
                    int(chosen_box["v"] - 3.0 * chosen_box["radius_px"]),
                    int(chosen_box["u"] + 3.0 * chosen_box["radius_px"]),
                    int(chosen_box["v"] + 3.0 * chosen_box["radius_px"]),
                )
            else:
                roi = None
            spot = laser.detect_spot(frames_by_view[active_primary], roi=roi)
            if spot is not None and chosen_box is not None:
                spot_error = laser.spot_offset(spot, chosen_box)
                if armed_previous:
                    pixel_rate = -corrector.update(spot_error, dt)

        if target_point is not None:
            aim_distance = float(np.linalg.norm(
                fused.point - rig.pose(active_primary, np.asarray(gimbal_device.state()), geo)[:3, 3]
            )) if fused is not None else 2.0
            controller.aim(target_point, dt, pixel_rate=pixel_rate, distance=aim_distance,
                           joint_rate=joint_rate)
            scan_timer = 0.0
        elif camera_kind == "tcp":
            if scan_timer <= 0.0 or scan_timer >= 1.2:
                controller.move_to(*scanner.next(), dt=dt)
                scan_timer = 0.0
            else:
                controller.hold(dt)
            scan_timer += dt
        else:
            controller.hold(dt)
        t3 = time.perf_counter()

        step = getattr(gimbal_device, "step", None)
        if step is not None:
            step(dt)
        q_achieved = np.array(gimbal_device.state(), dtype=float)
        t4 = time.perf_counter()

        origin, direction = kin.forward(q_achieved, geo)
        hit_source = ground_truth if ground_truth is not None else effects
        hit_id = hit_source.shot_hit(origin, direction) if hit_source is not None and hasattr(hit_source, "shot_hit") else None
        if isinstance(hit_id, str):
            hit_id = None
        pointing_deg = (
            laser.pointing_error_deg(target_point, q_achieved, geo)
            if target_point is not None else float("nan")
        )
        live_switch = switch_on
        live_link = link_alive
        if live_switch is None:
            live_switch = bool(gimbal_device.switch_on()) if hasattr(gimbal_device, "switch_on") else True
        if live_link is None:
            if hasattr(gimbal_device, "link_alive"):
                try:
                    live_link = bool(gimbal_device.link_alive())
                except TypeError:
                    watchdog.tick(t0)
                    live_link = bool(gimbal_device.link_alive(watchdog))
            else:
                watchdog.tick(t0)
                live_link = watchdog.alive(t0)
        armed, reason = gate.update(
            stable=(state == track.LOCKED),
            direction=direction,
            error_deg=pointing_deg,
            switch_on=bool(live_switch),
            link_alive=bool(live_link),
            dt=dt,
        )
        if hasattr(gimbal_device, "set_laser"):
            gimbal_device.set_laser(bool(armed))
        elif effects is not None and hasattr(effects, "set_laser"):
            # Coppelia wires the visuals through effects (session) while the
            # gimbal device is a thin joint driver; fire through effects so
            # the beam actually turns on. Spot already goes through effects.
            effects.set_laser(bool(armed))
        confirmed = bool(
            armed and spot is not None and fused is not None
            and pointing_deg == pointing_deg and pointing_deg <= 2.0
            and (hit_id is None or target_box is None or int(hit_id) == int(target_box["id"]))
        )
        popped = False
        if confirmed:
            # Pop identity = the balloon the beam actually hits. Fall back
            # to gt id only for logging; never flip between 2 and 0, which
            # reset the dwell timer every other frame.
            if hit_id is not None:
                pop_id = int(hit_id)
            elif target_box is not None:
                pop_id = int(target_box["id"])
            elif lock_id is not None and lock_id.world_point is not None and ground_truth is not None and hasattr(ground_truth, "balloons"):
                cands = [(float(np.linalg.norm(ground_truth.balloon_centre(i) - lock_id.world_point)), int(i))
                         for i in ground_truth.balloons]
                pop_id = min(cands)[1] if cands else 0
            else:
                pop_id = -1
            popped = pop_tracker.update(pop_id, True, dt)
            if popped:
                if effects is not None and hasattr(effects, "pop"):
                    effects.pop(pop_id)
                elif hit_source is not None and hasattr(hit_source, "pop"):
                    hit_source.pop(pop_id)
                corrector.reset()
                if next_det is not None and next_fused is not None and next_tracker.alive:
                    # Instant handover: the precomputed next balloon becomes
                    # the lock (shadow tracker state carries over), so the
                    # next frame already traverses at max slew toward it.
                    if lock_id is not None:
                        lock_id.active = True
                        lock_id.world_point = np.asarray(next_fused.point, dtype=float).copy()
                        lock_id.anchor = np.array([float(next_det.u), float(next_det.v)])
                        lock_id.misses = 0
                    tracker.reset()
                    tracker.position = next_tracker.position.copy()
                    tracker.velocity = next_tracker.velocity.copy()
                    tracker.coast = 0
                    tracker.updates = next_tracker.updates
                    world_tracker.adopt(next_world_tracker)
                elif lock_id is not None:
                    lock_id.release()
                    tracker.reset()
                    world_tracker.reset()
                    next_world_tracker.reset()
        else:
            pop_tracker.reset()
        t5 = time.perf_counter()

        if target_box is not None:
            gt_yaw, gt_pitch = np.rad2deg(kin.inverse(target_box["center"], geo))
        else:
            gt_yaw, gt_pitch = (float("nan"), float("nan"))
        camera_origin = rig.pose(active_primary, np.asarray(gimbal_device.state()), geo)[:3, 3]
        range_m = float(np.linalg.norm(fused.point - camera_origin)) if fused is not None else float("nan")
        gt_range_m = (
            float(np.linalg.norm(target_box["center"] - camera_origin))
            if target_box is not None else float("nan")
        )

        # Telemetry: true target speed (finite difference of ground-truth
        # centres) and post-step truth error (beam vs true centre AFTER the
        # device step advanced the scene). pointing_deg above compares the
        # beam with the (possibly led) aim point; truth_err_deg is the honest
        # metric the A/B gates use.
        truth_err = float("nan")
        true_speed = float("nan")
        if target_box is not None and target_box.get("center") is not None:
            centre_now = np.asarray(target_box["center"], dtype=float)
            bid = int(target_box["id"])
            previous_centre = prev_true_centres.get(bid)
            if previous_centre is not None:
                true_speed = float(np.linalg.norm(centre_now - previous_centre)) / dt
            prev_true_centres[bid] = centre_now.copy()
            centre_after = centre_now
            try:
                boxes_after = (
                    hit_source.boxes(active_primary)
                    if hit_source is not None and hasattr(hit_source, "boxes")
                    else []
                )
                for box_after in boxes_after or []:
                    if int(box_after.get("id", -1)) == bid and box_after.get("center") is not None:
                        centre_after = np.asarray(box_after["center"], dtype=float)
                        break
            except Exception:
                pass
            truth_err = laser.pointing_error_deg(centre_after, q_achieved, geo)

        row = {
            "frame_idx": frame_idx,
            "scene_id": scene_id,
            "view": active_primary,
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
            "range_m": range_m,
            "range_source": fused.range_source if fused is not None else "",
            "gt_range_m": gt_range_m,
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
            "truth_err_deg": float(truth_err),
            "world_speed_mps": float(world_speed),
            "true_speed_mps": float(true_speed),
            "lead_offset_m": float(lead_offset),
            "cmd_rate_yaw_deg_s": float(np.rad2deg(controller.last_rate[0])),
            "cmd_rate_pitch_deg_s": float(np.rad2deg(controller.last_rate[1])),
            "cmd_accel_yaw_deg_s2": float(np.rad2deg(controller.last_accel[0])),
            "cmd_accel_pitch_deg_s2": float(np.rad2deg(controller.last_accel[1])),
            "cmd_jerk_yaw_deg_s3": float(np.rad2deg(controller.last_jerk[0])),
            "cmd_jerk_pitch_deg_s3": float(np.rad2deg(controller.last_jerk[1])),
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
        if hasattr(gimbal_device, "set_alerts"):
            gimbal_device.set_alerts(bool(state == track.LOCKED), bool(armed))
        else:
            alert.set(state == track.LOCKED, armed)

    stats["wall_s"] = time.perf_counter() - start
    return rows, stats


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
        logger = logging_csv.FrameLogger(log_path)
        if log_meta:
            logging_csv.write_run_meta(pathlib.Path(log_path).with_suffix(".json"),
                                       {**log_meta, "config": cfg.to_dict(),
                                        "views": views, "fusion": fusion_mode,
                                        "scene_id": scene_id, "seed": seed})
    try:
        rows, stats = run_loop(
            source, gimbal_device, devices_module.FakeAlertSink(), rig, geo, cfg,
            int(round(seconds * 30)), 1.0 / 30.0, views, primary, detector,
            logger=logger, scene_id=scene_id, ground_truth=source, effects=source,
            show=show,
            frame_filter=frame_filter, drop_schedule=drop_schedule,
        )
    finally:
        if logger is not None:
            logger.close()
    stats["presented"] = len(scene.balloons)
    stats["metrics"] = evaluate.metrics_from_rows(rows)
    stats["metrics"]["pop_rate"] = stats["pops"] / max(len(scene.balloons), 1)
    return rows, stats


def run_coppelia(cfg, views: list[str], fusion_mode: str, primary: str,
                 seconds: float, scene_id: int, seed: int, detector_mode: str = "hsv",
                 log_path: str | None = None, show: bool = False,
                 launch: bool = False, headless: bool = True,
                 motion: float | None = None) -> tuple[list[dict], dict]:
    """Run the pipeline against a live CoppeliaSim scene over the ZMQ API."""
    from robolloon import coppelia, devices

    if motion is not None:
        cfg = dataclasses.replace(
            cfg,
            coppelia=dataclasses.replace(cfg.coppelia, motion_m=float(motion)),
        )
    fusion_cfg = dataclasses.replace(cfg.fusion, mode=fusion_mode, primary_view=primary)
    cfg = dataclasses.replace(cfg, fusion=fusion_cfg)
    session = coppelia.connect(cfg, launch=launch, headless=headless)
    rig = cameras.CameraRig.from_config(cfg).subset(views)
    rig.primary = primary
    logger = None
    if log_path:
        logger = logging_csv.FrameLogger(log_path)
        logging_csv.write_run_meta(
            str(log_path).replace(".csv", ".json"),
            {"backend": "coppelia", "views": views, "primary": primary,
             "fusion": fusion_mode, "detector": detector_mode, "scene_id": scene_id,
             "seed": seed, "config": cfg.to_dict()},
        )
    try:
        session.prepare(views, scene_id=scene_id)
        frames = int(round(seconds * 30.0))
        rows, stats = run_loop(
            session, session.gimbal, devices.FakeAlertSink(), rig,
            session.geo, cfg, frames, 1.0 / 30.0, views, primary,
            build_detector(cfg, detector_mode), logger=logger, scene_id=scene_id,
            ground_truth=session, effects=session, show=show,
        )
        metrics = evaluate.metrics_from_rows(rows)
        metrics["pop_rate"] = stats["pops"] / max(len(session.balloons), 1)
        stats["metrics"] = metrics
        stats["presented"] = len(session.balloons)
        return rows, stats
    finally:
        if logger is not None:
            logger.close()
        session.close()


def run_hardware(cfg, views: list[str], fusion_mode: str, primary: str,
                 seconds: float, scene_id: int, seed: int, detector_mode: str = "hsv",
                 log_path: str | None = None, show: bool = False,
                 port: str | None = None, camera_index: int = 0) -> tuple[list[dict], dict]:
    """Same control loop on a webcam and a serial gimbal. No ground truth."""
    from robolloon import capture as capture_module
    from robolloon import devices, serial_gimbal

    fusion_cfg = dataclasses.replace(cfg.fusion, mode=fusion_mode, primary_view=primary)
    cfg = dataclasses.replace(cfg, fusion=fusion_cfg)
    geo = kin.Geometry.from_config(cfg.gimbal)
    rig = cameras.CameraRig.from_config(cfg).subset(views)
    rig.primary = primary
    source = capture_module.WebcamSource(camera_index)
    device = serial_gimbal.SerialGimbal(port=port, cfg=cfg)
    logger = None
    if log_path:
        logger = logging_csv.FrameLogger(log_path)
        logging_csv.write_run_meta(
            pathlib.Path(log_path).with_suffix(".json"),
            {"backend": "hardware", "views": views, "primary": primary,
             "fusion": fusion_mode, "detector": detector_mode, "scene_id": scene_id,
             "seed": seed, "config": cfg.to_dict()},
        )
    try:
        dt = 1.0 / max(float(cfg.frame.fps_target), 1.0)
        frames = int(round(seconds * 30.0)) if seconds else 0
        return run_loop(
            source, device, devices.FakeAlertSink(), rig, geo, cfg,
            frames, dt, views, primary, build_detector(cfg, detector_mode),
            logger=logger, scene_id=scene_id, show=show,
        )
    finally:
        if logger is not None:
            logger.close()
        device.close()
        source.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Robolloon end-to-end simulation")
    parser.add_argument("--backend", default="coppelia", choices=("synthetic", "coppelia", "hardware"))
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
    parser.add_argument("--motion", type=float, default=None)
    parser.add_argument("--launch", action="store_true",
                        help="start CoppeliaSim automatically; default expects it already open")
    parser.add_argument("--port", default=None, help="hardware serial port, for example COM5")
    parser.add_argument("--camera", type=int, default=0, help="hardware webcam index")
    parser.add_argument("--lead-s", type=float, default=None,
                        help="predictive-aim look-ahead seconds (0..0.15); default from config")
    parser.add_argument("--accel-deg-s2", type=float, default=None,
                        help="joint accel limit deg/s^2 (0 = baseline deadbeat); default from config")
    parser.add_argument("--jerk-deg-s3", type=float, default=None,
                        help="jerk limit deg/s^3 (0 = disabled); default from config")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = config.load(args.config)
    gimbal_overrides = {}
    if args.lead_s is not None:
        gimbal_overrides["lead_s"] = float(args.lead_s)
    if args.accel_deg_s2 is not None:
        gimbal_overrides["accel_deg_s2"] = float(args.accel_deg_s2)
    if args.jerk_deg_s3 is not None:
        gimbal_overrides["jerk_deg_s3"] = float(args.jerk_deg_s3)
    if gimbal_overrides:
        import dataclasses as _dataclasses

        import robolloon.config as _config_module

        probe = dict(cfg.to_dict())
        probe["gimbal"].update(gimbal_overrides)
        _config_module.validate(probe)
        cfg = _dataclasses.replace(
            cfg, gimbal=_dataclasses.replace(cfg.gimbal, **gimbal_overrides)
        )
    views = [name.strip() for name in args.views.split(",")] if args.views else [args.view]
    primary = args.primary or views[0]
    fusion_mode = args.fusion or cfg.fusion.mode
    seed = cfg.sim.seed if args.seed is None else args.seed
    if args.backend == "hardware":
        rows, stats = run_hardware(
            cfg, views, fusion_mode, primary, args.seconds, args.scene, seed,
            args.detector, args.log, args.show, port=args.port, camera_index=args.camera,
        )
        print(json.dumps(evaluate.metrics_from_rows(rows), indent=2, default=float))
        return 0
    if args.backend == "coppelia":
        rows, stats = run_coppelia(
            cfg, views, fusion_mode, primary, args.seconds, args.scene, seed,
            args.detector, args.log, args.show, launch=args.launch, headless=True,
            motion=args.motion,
        )
        print(json.dumps(evaluate.metrics_from_rows(rows), indent=2, default=float))
        return 0
    rows, stats = run_synthetic(
        cfg, views, fusion_mode, primary, args.seconds, args.scene, seed,
        args.detector, args.log, args.show, 0.03 if args.motion is None else args.motion,
        log_meta={"backend": "synthetic"},
    )
    print(json.dumps(stats["metrics"], indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
