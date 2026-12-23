"""Per-frame CSV logging and run metadata."""

from __future__ import annotations

import csv
import json
import pathlib
from typing import Iterable

FIELDS = [
    "frame_idx", "scene_id", "view", "fusion", "t_monotonic_s", "t_sim_s",
    "det_count", "det_json", "filt_u", "filt_v", "lock_state", "laser_armed",
    "hit", "popped", "cmd_yaw", "cmd_pitch", "gt_yaw", "gt_pitch", "gt_box_json",
    "gt_count", "det_match", "range_m", "range_source", "gt_range_m", "spot_u", "spot_v", "spot_err_px", "point_err_deg", "lat_capture_ms", "lat_inference_ms",
    "lat_filter_ms", "lat_command_ms", "lat_slew_ms", "lat_total_ms", "dropped",
    # Gimbal plan telemetry (additive; old CSVs/parsers unaffected):
    # truth_err_deg = beam vs true target centre AFTER the sim step;
    # world/true speeds for filter-lag diagnosis; lead offset; commanded
    # joint rate/accel/jerk from the controller (command-space proxies).
    "truth_err_deg", "world_speed_mps", "true_speed_mps", "lead_offset_m",
    "cmd_rate_yaw_deg_s", "cmd_rate_pitch_deg_s",
    "cmd_accel_yaw_deg_s2", "cmd_accel_pitch_deg_s2",
    "cmd_jerk_yaw_deg_s3", "cmd_jerk_pitch_deg_s3",
]


class FrameLogger:
    def __init__(self, path: str | pathlib.Path):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=FIELDS)
        self._writer.writeheader()
        self.rows = 0

    def write(self, row: dict) -> None:
        clean = {key: row.get(key, "") for key in FIELDS}
        for key, value in list(clean.items()):
            if isinstance(value, float):
                clean[key] = f"{value:.6f}"
        self._writer.writerow(clean)
        self._handle.flush()
        self.rows += 1

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self) -> "FrameLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def read_rows(path: str | pathlib.Path) -> list[dict]:
    with pathlib.Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_run_meta(path: str | pathlib.Path, meta: dict) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, default=str)


def read_run_meta(path: str | pathlib.Path) -> dict:
    with pathlib.Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_rows(path: str | pathlib.Path, rows: Iterable[dict]) -> None:
    with FrameLogger(path) as logger:
        for row in rows:
            logger.write(row)
