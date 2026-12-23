"""Tests for predictive aim, accel-limited motion and telemetry.

Run from the Robolloon folder:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import dataclasses
import pathlib
import unittest

import numpy as np
import yaml

from robolloon import config, evaluate, gimbal as gimbal_module, kinematics as kin, logging as logging_module
from robolloon import track as track_module

ROOT = pathlib.Path(__file__).resolve().parents[1]
DT = 1.0 / 30.0


def load_cfg(**gimbal_overrides):
    cfg = config.load()
    if gimbal_overrides:
        cfg = dataclasses.replace(
            cfg, gimbal=dataclasses.replace(cfg.gimbal, **gimbal_overrides)
        )
    return cfg


class RecordingDevice:
    def __init__(self):
        self.q = np.zeros(2)
        self.commands: list[np.ndarray] = []

    def command(self, yaw: float, pitch: float) -> None:
        self.q = np.array([float(yaw), float(pitch)])
        self.commands.append(self.q.copy())

    def state(self) -> tuple[float, float]:
        return float(self.q[0]), float(self.q[1])


def point_for(yaw_deg: float, pitch_deg: float, cfg) -> np.ndarray:
    geo = kin.Geometry.from_config(cfg.gimbal)
    q = np.deg2rad([yaw_deg, pitch_deg])
    return kin.beam_point(q, geo, 1.5)


class WorldTrackerTest(unittest.TestCase):
    def test_constant_velocity_is_learned_and_predicted(self):
        tracker = track_module.WorldTracker(alpha=0.5, beta=0.15)
        point = np.array([1.0, 0.0, 0.5])
        velocity = np.array([1.0, 0.2, -0.1])
        for _ in range(40):
            tracker.update(point, DT)
            point = point + velocity * DT
        self.assertAlmostEqual(float(tracker.velocity[0]), 1.0, delta=0.2)
        self.assertAlmostEqual(float(tracker.velocity[1]), 0.2, delta=0.1)
        predicted = tracker.predict(DT)
        self.assertIsNotNone(predicted)
        self.assertGreater(float(predicted[0]), float(tracker.position[0]))

    def test_jump_resets_velocity(self):
        tracker = track_module.WorldTracker(alpha=0.5, beta=0.15, jump_limit_m=0.25)
        for i in range(10):
            tracker.update(np.array([1.0 + 0.03 * i, 0.0, 0.5]), DT)
        far = np.array([2.0, 0.5, 0.5])
        tracker.update(far, DT)
        np.testing.assert_allclose(tracker.position, far)
        np.testing.assert_allclose(tracker.velocity, np.zeros(3))

    def test_speed_is_clamped(self):
        tracker = track_module.WorldTracker(alpha=0.5, beta=0.15, max_speed_mps=3.0)
        point = np.array([1.0, 0.0, 0.5])
        for _ in range(60):
            tracker.update(point, DT)
            point = point + np.array([5.0 * DT, 0.0, 0.0])
        self.assertLessEqual(float(np.linalg.norm(tracker.velocity)), 3.0 + 1e-9)

    def test_empty_and_reset(self):
        tracker = track_module.WorldTracker()
        self.assertIsNone(tracker.predict(0.033))
        tracker.update(np.array([1.0, 0.0, 0.5]), DT)
        tracker.reset()
        self.assertIsNone(tracker.position)
        self.assertIsNone(tracker.predict(0.033))


class ConfigTest(unittest.TestCase):
    def test_default_lead_on_shaping_off(self):
        # Shipped default after the 2026-12-22 CoppeliaSim A/B: lead on,
        # accel shaping off (see environment/config.yaml comment).
        cfg = load_cfg()
        self.assertAlmostEqual(float(cfg.gimbal.lead_s), 0.033, delta=1e-12)
        self.assertEqual(float(cfg.gimbal.accel_deg_s2), 0.0)
        self.assertFalse(bool(cfg.gimbal.joint_ff))

    def test_lead_above_cap_is_rejected(self):
        raw = yaml.safe_load((ROOT / "environment" / "config.yaml").read_text(encoding="utf-8"))
        raw["gimbal"]["lead_s"] = 0.20
        with self.assertRaises(config.ConfigError):
            config.validate(raw)


class GimbalShaperTest(unittest.TestCase):
    def make_controller(self, **overrides):
        cfg = load_cfg(**overrides)
        geo = kin.Geometry.from_config(cfg.gimbal)
        device = RecordingDevice()
        controller = gimbal_module.GimbalController(device, geo, cfg)
        return controller, device, cfg

    def test_deadbeat_preserved_when_accel_off(self):
        controller, device, cfg = self.make_controller(accel_deg_s2=0.0)
        point = point_for(30.0, 10.0, cfg)
        controller.aim(point, DT)
        yaw1, pitch1 = np.rad2deg(device.q)
        self.assertAlmostEqual(float(yaw1), 8.0, delta=1e-6)
        self.assertAlmostEqual(float(pitch1), 8.0, delta=1e-6)
        for _ in range(10):
            controller.aim(point, DT)
        yaw, pitch = np.rad2deg(device.q)
        self.assertAlmostEqual(float(yaw), 30.0, delta=1e-4)
        self.assertAlmostEqual(float(pitch), 10.0, delta=1e-4)

    def test_accel_limit_ramps_without_slam_or_overshoot(self):
        controller, device, cfg = self.make_controller(accel_deg_s2=4000.0)
        point = point_for(60.0, 0.0, cfg)
        rates = []
        for _ in range(40):
            controller.aim(point, DT)
            rates.append(float(np.rad2deg(controller.last_rate[0])))
            self.assertLessEqual(abs(float(np.rad2deg(device.q[0]))), 60.0 + 0.5)
        # First tick cannot exceed accel * dt.
        self.assertLessEqual(abs(rates[0]), 4000.0 * DT + 1e-6)
        # Velocity never changes faster than the accel limit.
        for prev, cur in zip(rates, rates[1:]):
            self.assertLessEqual(abs(cur - prev), 4000.0 * DT + 1e-6)
        yaw = float(np.rad2deg(device.q[0]))
        self.assertAlmostEqual(yaw, 60.0, delta=0.5)

    def test_reversal_is_smooth(self):
        controller, device, cfg = self.make_controller(accel_deg_s2=4000.0)
        point_a = point_for(60.0, 0.0, cfg)
        point_b = point_for(-60.0, 0.0, cfg)
        for _ in range(12):
            controller.aim(point_a, DT)
        rates = []
        for _ in range(40):
            controller.aim(point_b, DT)
            rates.append(float(np.rad2deg(controller.last_rate[0])))
        for prev, cur in zip(rates, rates[1:]):
            self.assertLessEqual(abs(cur - prev), 4000.0 * DT + 1e-6)
        self.assertLess(min(rates), 0.0)
        self.assertLessEqual(rates[-1], 0.0)
        self.assertAlmostEqual(float(np.rad2deg(device.q[0])), -60.0, delta=1.0)

    def test_deadband_settles(self):
        controller, device, cfg = self.make_controller(
            accel_deg_s2=4000.0, deadband_deg=0.1
        )
        point = point_for(0.05, 0.0, cfg)
        for _ in range(10):
            controller.aim(point, DT)
        self.assertLess(float(np.degrees(np.linalg.norm(controller.qdot))), 1.0)

    def test_jerk_limit_bounds_accel_change(self):
        jerk = 20000.0
        controller, device, cfg = self.make_controller(
            accel_deg_s2=4000.0, jerk_deg_s3=jerk
        )
        # Jerk limiting here bounds how fast the commanded acceleration can
        # ramp (from rest, and on reversals). It is not a trajectory planner:
        # at the max-rate saturation corner the sampled accel drops to zero
        # when the velocity clip engages, and a reactive P law with a jerk
        # clip cannot plan short moves. Jerk is therefore optional and off
        # by default (plan Phase 3); this checks the ramp-up guarantee.
        point = point_for(60.0, 0.0, cfg)
        accels = []
        for _ in range(4):
            controller.aim(point, DT)
            accels.append(float(np.rad2deg(controller.last_accel[0])))
        for prev, cur in zip(accels, accels[1:]):
            self.assertLessEqual(abs(cur - prev), jerk * DT + 1e-6)

    def test_hold_brakes_smoothly(self):
        controller, device, cfg = self.make_controller(accel_deg_s2=4000.0)
        point = point_for(60.0, 0.0, cfg)
        for _ in range(10):
            controller.aim(point, DT)
        speeds = []
        for _ in range(15):
            controller.hold()
            speeds.append(abs(float(np.rad2deg(controller.qdot[0]))))
        for prev, cur in zip(speeds, speeds[1:]):
            self.assertLessEqual(cur, prev + 1e-9)


class JointRateTest(unittest.TestCase):
    def test_joint_rate_direction(self):
        from robolloon import run as run_module

        cfg = load_cfg()
        geo = kin.Geometry.from_config(cfg.gimbal)
        rate = run_module._joint_rate(
            np.array([1.0, 0.0, 0.5]), np.array([0.0, 1.0, 0.0]), geo
        )
        self.assertGreater(float(rate[0]), 0.0)  # +Y motion -> +yaw rate
        self.assertAlmostEqual(float(rate[0]), 1.0, delta=0.15)


class TelemetryTest(unittest.TestCase):
    def test_new_log_fields_exist(self):
        for name in (
            "truth_err_deg",
            "world_speed_mps",
            "true_speed_mps",
            "lead_offset_m",
            "cmd_rate_yaw_deg_s",
            "cmd_accel_yaw_deg_s2",
            "cmd_jerk_yaw_deg_s3",
        ):
            self.assertIn(name, logging_module.FIELDS)

    def test_metrics_summarise_truth_and_motion(self):
        rows = []
        for i in range(10):
            rows.append(
                {
                    "t_sim_s": i * DT,
                    "laser_armed": 1,
                    "point_err_deg": 0.2,
                    "truth_err_deg": 0.4,
                    "world_speed_mps": 1.5,
                    "true_speed_mps": 1.6,
                    "lead_offset_m": 0.05,
                    "cmd_rate_yaw_deg_s": 100.0 if i < 5 else -100.0,
                    "cmd_rate_pitch_deg_s": 0.0,
                    "cmd_accel_yaw_deg_s2": 4000.0,
                    "cmd_accel_pitch_deg_s2": 0.0,
                    "cmd_jerk_yaw_deg_s3": 20000.0,
                    "cmd_jerk_pitch_deg_s3": 0.0,
                    "lat_total_ms": 80.0,
                    "hit": 1,
                    "popped": 0,
                    "gt_count": 3,
                    "det_count": 3,
                    "det_match": 1,
                    "lock_state": "LOCKED",
                }
            )
        metrics = evaluate.metrics_from_rows(rows)
        self.assertAlmostEqual(float(metrics["truth_rms_deg"]), 0.4, delta=1e-9)
        self.assertAlmostEqual(float(metrics["cmd_accel_peak_deg_s2"]), 4000.0, delta=1e-9)
        self.assertGreaterEqual(int(metrics["reversal_count"]), 1)


if __name__ == "__main__":
    unittest.main()
