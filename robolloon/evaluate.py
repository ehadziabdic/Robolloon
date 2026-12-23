"""Metrics over logged rows and the camera comparison decision."""

from __future__ import annotations

import json
import math
from collections import defaultdict

import numpy as np

LOCK_STATES = {"LOCKED", "ARMED", "HIT", "POPPED"}


def _f(row: dict, key: str, default: float = float("nan")) -> float:
    try:
        value = row[key]
    except (KeyError, TypeError):
        return default
    if value in ("", None):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _b(row: dict, key: str) -> bool:
    value = row.get(key, "")
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in ("1", "true", "yes")


def _visible(row: dict) -> bool:
    text = str(row.get("gt_box_json", "")).strip()
    return bool(text) and text not in ("[]", "None", "nan")


def detect_match(row: dict) -> bool:
    boxes = _boxes(row)
    for detection in json.loads(row.get("det_json") or "[]"):
        for box in boxes:
            if abs(detection["u"] - box["u"]) <= box["w"] / 2.0 and abs(detection["v"] - box["v"]) <= box["h"] / 2.0:
                return True
    return False


def _boxes(row: dict) -> list[dict]:
    text = str(row.get("gt_box_json", "")).strip()
    if not text:
        return []
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return []
    if isinstance(value, dict):
        return [value]
    return value if isinstance(value, list) else []


def visible(row: dict) -> bool:
    count = _f(row, "gt_count")
    if np.isfinite(count):
        return count > 0
    return _visible(row)


def rms_angular_error(rows: list[dict]) -> float:
    values = []
    for row in rows:
        error = _f(row, "point_err_deg")
        if not np.isfinite(error):
            target_yaw = _f(row, "gt_yaw")
            command_yaw = _f(row, "cmd_yaw")
            target_pitch = _f(row, "gt_pitch")
            command_pitch = _f(row, "cmd_pitch")
            if not all(np.isfinite([target_yaw, command_yaw, target_pitch, command_pitch])):
                continue
            yaw = math.radians(target_yaw - command_yaw)
            yaw = (yaw + math.pi) % (2.0 * math.pi) - math.pi
            pitch = math.radians(target_pitch - command_pitch)
            error = np.rad2deg(np.hypot(yaw, pitch))
        values.append(float(error) ** 2)
    return float(np.sqrt(np.mean(values))) if values else float("nan")


def hit_rate(rows: list[dict]) -> float:
    armed = [row for row in rows if _b(row, "laser_armed")]
    if not armed:
        return float("nan")
    return sum(1 for row in armed if _b(row, "hit")) / len(armed)


def false_activation_bound(empty_scenes: int) -> tuple[float, str]:
    if empty_scenes <= 0:
        raise ValueError("empty_scenes must be positive")
    upper = 3.0 / float(empty_scenes)
    return upper, (
        f"0 events in {empty_scenes} independent scenes gives a 95 percent "
        f"upper bound of {upper:.3f}"
    )


def percentile(values, q: float) -> float:
    values = [float(v) for v in values if np.isfinite(v)]
    if not values:
        return float("nan")
    return float(np.percentile(values, q))


def time_to_lock(rows: list[dict]) -> tuple[float, float]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(str(row.get("scene_id", "0")), str(row.get("view", "")))].append(row)
    values = []
    for group in groups.values():
        group.sort(key=lambda r: _f(r, "t_sim_s", 0.0))
        first_visible = next((_f(r, "t_sim_s", 0.0) for r in group if visible(r)), None)
        if first_visible is None:
            continue
        locked = next(
            (
                _f(r, "t_sim_s", 0.0)
                for r in group
                if _f(r, "t_sim_s", 0.0) >= first_visible
                and str(r.get("lock_state", "")) in LOCK_STATES
            ),
            None,
        )
        values.append(locked - first_visible if locked is not None else float("inf"))
    if not values:
        return float("nan"), float("nan")
    return float(np.median(values)), percentile(values, 95)


def drop_rate(rows: list[dict]) -> float:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(str(row.get("scene_id", "0")), str(row.get("view", "")))].append(row)
    drops = 0
    visible_time = 0.0
    for group in groups.values():
        group.sort(key=lambda r: _f(r, "t_sim_s", 0.0))
        previous = False
        for row in group:
            shown = visible(row)
            if shown:
                visible_time += 1.0 / 30.0
            locked = str(row.get("lock_state", "")) in LOCK_STATES
            if shown and previous and not locked:
                drops += 1
            previous = locked
    if visible_time <= 0:
        return float("nan")
    return drops / (visible_time / 60.0)


def metrics_from_rows(rows: list[dict]) -> dict:
    visible_rows = [row for row in rows if visible(row)]
    detected = [
        row for row in visible_rows
        if _b(row, "det_match") or _f(row, "det_count", 0.0) > 0
    ]
    armed = [row for row in rows if _b(row, "laser_armed")]
    locked = [row for row in visible_rows if str(row.get("lock_state", "")) in LOCK_STATES]
    errors = [_f(row, "point_err_deg") for row in armed]
    errors = [value for value in errors if np.isfinite(value)]
    ttl_med, ttl_p95 = time_to_lock(rows)
    cost = percentile([_f(row, "lat_total_ms") for row in rows], 50)
    result = {
        "frames": len(rows),
        "visible_frames": len(visible_rows),
        "detection_rate": len(detected) / len(visible_rows) if visible_rows else float("nan"),
        "lock_rate": len(locked) / len(visible_rows) if visible_rows else float("nan"),
        "armed_frames": len(armed),
        "hit_rate": sum(1 for row in armed if _b(row, "hit")) / len(armed) if armed else float("nan"),
        "rms_deg": float(np.sqrt(np.mean(np.square(errors)))) if errors else float("nan"),
        "p95_deg": percentile(errors, 95),
        "pops": sum(1 for row in rows if _b(row, "popped")),
        "ttl_median_s": ttl_med,
        "ttl_p95_s": ttl_p95,
        "drop_per_min": drop_rate(rows),
        "cost_ms": cost,
        "fps_capacity": 1000.0 / cost if np.isfinite(cost) and cost > 0 else float("nan"),
    }
    ranges = [_f(row, "range_m") for row in armed]
    gt_ranges = [_f(row, "gt_range_m") for row in armed]
    range_errors = [abs(a - b) for a, b in zip(ranges, gt_ranges)
                    if np.isfinite(a) and np.isfinite(b)]
    result["range_rms_m"] = float(np.sqrt(np.mean(np.square(range_errors)))) if range_errors else float("nan")
    result["range_n"] = len(range_errors)

    # Gimbal-plan telemetry (additive; absent columns yield NaN metrics).
    def _mags(yaw_key: str, pitch_key: str) -> list[float]:
        values = []
        for row in rows:
            yaw_v, pitch_v = _f(row, yaw_key), _f(row, pitch_key)
            if np.isfinite(yaw_v) and np.isfinite(pitch_v):
                values.append(float(np.hypot(yaw_v, pitch_v)))
        return values

    def _rms(values) -> float:
        return float(np.sqrt(np.mean(np.square(values)))) if values else float("nan")

    def _peak(values) -> float:
        return float(max(values)) if values else float("nan")

    truth_armed = [_f(row, "truth_err_deg") for row in armed
                   if np.isfinite(_f(row, "truth_err_deg"))]
    truth_all = [_f(row, "truth_err_deg") for row in rows
                 if np.isfinite(_f(row, "truth_err_deg"))]
    truth_values = truth_armed if truth_armed else truth_all
    result["truth_rms_deg"] = _rms(truth_values)
    result["truth_p95_deg"] = percentile(truth_values, 95) if truth_values else float("nan")
    result["truth_n"] = len(truth_values)

    for prefix, key in (("world_speed", "world_speed_mps"), ("true_speed", "true_speed_mps"),
                        ("lead_offset", "lead_offset_m")):
        values = [value for value in (_f(row, key) for row in rows) if np.isfinite(value)]
        result[f"{prefix}_median"] = percentile(values, 50) if values else float("nan")
        result[f"{prefix}_p95"] = percentile(values, 95) if values else float("nan")

    rate_mags = _mags("cmd_rate_yaw_deg_s", "cmd_rate_pitch_deg_s")
    accel_mags = _mags("cmd_accel_yaw_deg_s2", "cmd_accel_pitch_deg_s2")
    jerk_mags = _mags("cmd_jerk_yaw_deg_s3", "cmd_jerk_pitch_deg_s3")
    result["cmd_rate_peak_deg_s"] = _peak(rate_mags)
    result["cmd_rate_rms_deg_s"] = _rms(rate_mags)
    result["cmd_accel_peak_deg_s2"] = _peak(accel_mags)
    result["cmd_accel_rms_deg_s2"] = _rms(accel_mags)
    result["cmd_jerk_peak_deg_s3"] = _peak(jerk_mags)
    result["cmd_jerk_rms_deg_s3"] = _rms(jerk_mags)

    reversals = 0
    for key in ("cmd_rate_yaw_deg_s", "cmd_rate_pitch_deg_s"):
        prev_sign = 0
        for row in rows:
            value = _f(row, key)
            if not np.isfinite(value) or abs(value) <= 10.0:
                continue
            sign = 1 if value > 0 else -1
            if prev_sign and sign != prev_sign:
                reversals += 1
            prev_sign = sign
    result["reversal_count"] = reversals
    times = [_f(row, "t_sim_s") for row in rows if np.isfinite(_f(row, "t_sim_s"))]
    duration_s = (max(times) - min(times)) if len(times) >= 2 and max(times) > min(times) else 0.0
    if duration_s <= 0.0:
        duration_s = len(rows) / 30.0
    result["reversals_per_s"] = reversals / duration_s if duration_s > 0 else float("nan")
    pops_total = sum(1 for row in rows if _b(row, "popped"))
    result["pop_rate"] = float("nan")  # runner attaches pops/presented
    result["pops_total"] = pops_total
    return result


def summarise(rows: list[dict]) -> dict:
    return metrics_from_rows(rows)


def compare_table(results: list[dict]) -> str:
    header = (
        "| ID | Views | Fusion | Detect | RMS deg | Hit | Pop rate | Lock s | Drop/min | Cost ms |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    lines = []
    for result in results:
        metrics = result["metrics"]
        lines.append(
            f"| {result['id']} | {result['label']} | {result['fusion']} | "
            f"{_fmt(metrics.get('detection_rate'), 3)} | {_fmt(metrics.get('rms_deg'), 2)} | "
            f"{_fmt(metrics.get('hit_rate'), 3)} | "
            f"{_fmt(metrics.get('pop_rate'), 3)} | "
            f"{_fmt(metrics.get('ttl_median_s'), 2)} | {_fmt(metrics.get('drop_per_min'), 2)} | "
            f"{_fmt(metrics.get('cost_ms'), 1)} |"
        )
    return header + "\n".join(lines) + "\n"


def _fmt(value, digits: int) -> str:
    if value is None:
        return "-"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "-"
    return f"{number:.{digits}f}"


def _accuracy(metrics: dict) -> float:
    """Armed RMS when available, otherwise the pre-arm diagnostic."""
    rms = metrics.get("rms_deg")
    if rms is not None and np.isfinite(_as_float(rms)):
        return _as_float(rms)
    return _as_float(metrics.get("rms_deg"))


def _as_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def decide(results: list[dict], baseline_ids: tuple[str, ...] = ("A", "B"),
           gain: float = 0.20, loss: float = 0.20) -> list[dict]:
    """Apply the pre-registered decision rule to the comparison results."""
    fixed = [result for result in results if result["id"] in baseline_ids]
    if not fixed:
        raise ValueError("no fixed-view baseline in the results")
    baseline = min(
        fixed,
        key=lambda r: _accuracy(r["metrics"]) if np.isfinite(_accuracy(r["metrics"])) else float("inf"),
    )
    base = baseline["metrics"]
    base_rms = _accuracy(base)
    decisions = []
    for result in results:
        if result is baseline:
            continue
        metrics = result["metrics"]
        rms_gain = _gain(base_rms, _accuracy(metrics))
        pop_gain = _gain_percent(base.get("pop_rate"), metrics.get("pop_rate"))
        ttl_loss = _loss(base.get("ttl_median_s"), metrics.get("ttl_median_s"))
        cost_loss = _loss(base.get("cost_ms"), metrics.get("cost_ms"))
        accuracy_ok = max(rms_gain, pop_gain) >= gain
        cost_ok = ttl_loss <= loss and cost_loss <= loss
        decisions.append(
            {
                "id": result["id"],
                "baseline": baseline["id"],
                "rms_gain": rms_gain,
                "pop_gain": pop_gain,
                "ttl_loss": ttl_loss,
                "cost_loss": cost_loss,
                "replaces": bool(accuracy_ok and cost_ok),
            }
        )
    return decisions


def _gain(baseline, value) -> float:
    baseline = _as_float(baseline)
    value = _as_float(value)
    if not np.isfinite(value):
        return float("-inf")
    if not np.isfinite(baseline):
        return float("inf")
    if baseline <= 0.0:
        return float("inf") if value > 0.0 else 0.0
    return (baseline - value) / baseline


def _gain_percent(baseline, value) -> float:
    baseline = _as_float(baseline)
    value = _as_float(value)
    if not np.isfinite(value):
        return float("-inf")
    if not np.isfinite(baseline):
        return float("inf")
    if baseline <= 0.0:
        return float("inf") if value > 0.0 else 0.0
    return (value - baseline) / baseline


def _loss(baseline, value) -> float:
    baseline = _as_float(baseline)
    value = _as_float(value)
    if not np.isfinite(baseline):
        return 0.0 if np.isfinite(value) else float("inf")
    if not np.isfinite(value):
        return float("inf")
    if baseline <= 0.0:
        return 0.0 if value <= 0.0 else float("inf")
    return (value - baseline) / baseline
