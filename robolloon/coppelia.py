"""CoppeliaSim backend for Robolloon.

The scene in ``environment/robolloon_scene.ttt`` is opened over the ZMQ remote API. The Python pipeline never
sees simulator handles: this module gives it frames, joint angles and ground
truth through the same interfaces as the synthetic backend.

CoppeliaSim coordinates and conventions:

- world is +Z up, +X forward, matching the pipeline.
- a vision sensor's local +Z is forward, +X left, +Y up. The OpenCV camera
  pose used by the pipeline has +X right and +Y down, so the rotation columns
  are flipped in X and Y when a pose is sent to a sensor.
- ``getVisionSensorImg`` returns bottom-up RGB; ``getVisionSensorDepth`` with
  option 1 returns metres as float32.

Balloons move on deterministic slow sine paths around their scene positions.
A hit hides the balloon below the floor; ``restore`` puts everything back.
"""

from __future__ import annotations

import math
import pathlib
import time
from typing import Sequence

import cv2
import numpy as np

from robolloon import config, kinematics as kin

ROOT = pathlib.Path(__file__).resolve().parents[1]
SENSOR_FLIP = np.diag([-1.0, -1.0, 1.0])


def connect(cfg, launch: bool = False, headless: bool = True):
    """Connect to CoppeliaSim. Optionally start it with the configured scene.

    When ``launch`` is true the simulator is started as a normal subprocess and
    we wait for its ZMQ port before creating the client. This avoids the Python
    client's in-process launcher, which keeps the interpreter alive on exit.
    """
    from coppeliasim_zmqremoteapi_client import RemoteAPIClient

    proc = None
    if launch:
        import subprocess
        import time

        args = [cfg.coppelia.executable]
        if headless:
            args.append("-h")
        args.append(str(ROOT / cfg.coppelia.scene))
        proc = subprocess.Popen(args, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        # The ZMQ add-on opens its port about two seconds after start. The
        # client itself launches a second simulator on import, so connect
        # only once the port is live.
        import socket

        for _ in range(120):
            try:
                with socket.create_connection((cfg.coppelia.host, cfg.coppelia.port), 0.2):
                    break
            except OSError:
                if proc.poll() is not None:
                    raise RuntimeError("CoppeliaSim exited before ZMQ was ready")
                time.sleep(0.25)
        else:
            proc.terminate()
            raise RuntimeError("CoppeliaSim ZMQ port did not open in time")

        # The add-on opens the port before the API is fully ready. Wait a
        # moment, then retry require until the server answers.
        time.sleep(1.0)

    last_error = None
    client = None
    sim = None
    for _ in range(20):
        client = RemoteAPIClient(host=cfg.coppelia.host, port=cfg.coppelia.port)
        try:
            import zmq

            client.socket.setsockopt(zmq.RCVTIMEO, 8000)
            client.socket.setsockopt(zmq.SNDTIMEO, 8000)
            client.socket.setsockopt(zmq.LINGER, 0)
        except Exception:
            pass
        try:
            sim = client.require("sim")
            break
        except Exception as exc:
            last_error = exc
            try:
                client.context.term()
            except Exception:
                pass
            time.sleep(0.5)
    if sim is None:
        if proc is not None:
            proc.terminate()
        raise RuntimeError(f"CoppeliaSim ZMQ API was not ready: {last_error}")
    return CoppeliaSession(cfg, client, sim, proc)


def _matrix12(pose: np.ndarray) -> list[float]:
    """World transform as a 12-value list [row0 xyz t, row1..., row2...]."""
    return np.column_stack((pose[:3, :3], pose[:3, 3])).ravel().tolist()


def _sensor_matrix_to_pose(matrix12) -> np.ndarray:
    """Inverse of _pose_to_sensor_matrix: CoppeliaSim sensor axes -> OpenCV pose."""
    m = np.asarray(matrix12, dtype=float).reshape(3, 4)
    pose = np.eye(4)
    pose[:3, :3] = m[:3, :3] @ SENSOR_FLIP
    pose[:3, 3] = m[:3, 3]
    return pose


def _pose_to_sensor_matrix(pose: np.ndarray) -> list[float]:
    return np.column_stack((pose[:3, :3] @ SENSOR_FLIP, pose[:3, 3])).ravel().tolist()


def _image_from_bytes(data, width: int, height: int) -> np.ndarray:
    return np.frombuffer(bytes(data), dtype=np.uint8).reshape(height, width, 3)[::-1, :, ::-1].copy()


def _depth_from_bytes(data, width: int, height: int) -> np.ndarray:
    return np.frombuffer(bytes(data), dtype=np.float32).reshape(height, width)[::-1].copy()


def _ray_sphere(origin: np.ndarray, direction: np.ndarray,
                centre: np.ndarray, radius: float) -> float | None:
    offset = origin - centre
    b = 2.0 * float(np.dot(offset, direction))
    c = float(np.dot(offset, offset) - radius ** 2)
    discriminant = b * b - 4.0 * c
    if discriminant < 0.0:
        return None
    roots = [(-b - math.sqrt(discriminant)) / 2.0, (-b + math.sqrt(discriminant)) / 2.0]
    positive = [value for value in roots if value > 1e-6]
    return min(positive) if positive else None


class CoppeliaGimbal:
    """Commands the two kinematic joints in radians."""

    def __init__(self, session: "CoppeliaSession"):
        self.session = session
        self.q = np.zeros(2, dtype=float)

    def command(self, yaw: float, pitch: float) -> None:
        self.q = np.array([float(yaw), float(pitch)], dtype=float)
        self.session.set_joints(self.q)

    def state(self) -> tuple[float, float]:
        return float(self.q[0]), float(self.q[1])

    def step(self, dt: float) -> None:
        self.session.step(float(dt))


class CoppeliaSession:
    """Frame source, gimbal driver and ground truth for one simulation run."""

    def __init__(self, cfg, client, sim, proc=None):
        self.cfg = cfg
        self.client = client
        self.sim = sim
        self.proc = proc
        base = np.asarray(self.cfg.gimbal.base, dtype=float)
        self.geo = kin.Geometry(
            base_pose=kin.translation(*base),
            pan_origin=base.copy(),
            pan_rotation=np.eye(3),
            L1=float(self.cfg.gimbal.L1),
            L2=float(self.cfg.gimbal.L2),
            pan_limit=float(np.deg2rad(self.cfg.gimbal.pan_limit_deg)),
            pitch_limit=float(np.deg2rad(self.cfg.gimbal.pitch_limit_deg)),
        )
        self.joints: dict[str, int] = {}
        self.balloons: dict[int, int] = {}
        self.original: dict[int, np.ndarray] = {}
        self.popped: set[int] = set()
        self.sensors: dict[str, int] = {}
        self.view_sensors: dict[str, int] = {}
        self._scene_poses: dict[str, np.ndarray] = {}
        self._created_balloons: list[int] = []
        self.laser_beam: int | None = None
        self.laser_spot: int | None = None
        self.laser_on = False
        self.laser_origin: np.ndarray | None = None
        self.laser_direction: np.ndarray | None = None
        self.pristine: dict[int, np.ndarray] = {}
        self.shot = None
        self.t = 0.0
        self.scene_id = 0
        self.gimbal = CoppeliaGimbal(self)
        self.started = False
        self.stepping = False

    def _stop_if_running(self) -> None:
        sim = self.sim
        if sim.getSimulationState() != sim.simulation_stopped:
            try:
                sim.stopSimulation(True)
            except Exception:
                pass

    def _cleanup_leaked_objects(self) -> None:
        """Remove runtime objects left behind by a killed previous run.

        Scene-owned sensors, bodies and laser shapes (``use_scene_sensors``)
        are part of the .ttt file and must never be removed here.
        """
        sim = self.sim
        if bool(getattr(self.cfg.coppelia, "use_scene_sensors", True)):
            paths = tuple(f"/balloon{i}" for i in range(4, 11))
        else:
            paths = (
                "/robolloon_sensor_external", "/robolloon_sensor_mast", "/robolloon_sensor_tcp",
                "/robolloon_laser_beam", "/robolloon_laser_spot",
                "/balloon4", "/balloon5", "/balloon6", "/balloon7", "/balloon8", "/balloon9", "/balloon10",
            )
        for path in paths:
            try:
                handle = sim.getObject(path)
                sim.removeObjects([handle])
            except Exception:
                pass

    def prepare(self, views: Sequence[str], scene_id: int = 0) -> None:
        sim = self.sim
        self.scene_id = int(scene_id)
        # Creating or moving objects while the sim runs can stall the ZMQ
        # stepping handshake, so stop first and restart in stepping mode.
        self._stop_if_running()
        self._cleanup_leaked_objects()
        self.joints = {
            "pan": sim.getObject("/base/pan"),
            "tilt": sim.getObject("/base/pan/holder/tilt"),
        }
        for handle in self.joints.values():
            sim.setJointMode(handle, sim.jointmode_kinematic, 0)
            sim.setJointPosition(handle, 0.0)
        count = min(int(self.cfg.sim.balloons), 3)
        rng = np.random.default_rng(int(self.cfg.sim.seed) + int(scene_id))
        for index in range(count):
            handle = sim.getObject(f"/balloon{index + 1}")
            self.balloons[index] = handle
            if index not in self.pristine:
                current = np.asarray(sim.getObjectPosition(handle, sim.handle_world), dtype=float)
                self.pristine[index] = current.copy()
            base = self.pristine[index].copy()
            sim.setObjectPosition(handle, base.tolist(), sim.handle_world)
            if int(scene_id):
                base = base + rng.uniform(-0.10, 0.10, size=3) * np.array([0.25, 1.0, 1.0])
                sim.setObjectPosition(handle, base.tolist(), sim.handle_world)
            self.original[index] = base.copy()

        # Extra balloons beyond the 3 baked into the scene.
        self._created_balloons = []
        for index in range(count, int(self.cfg.sim.balloons)):
            proto = self.balloons.get(0)
            if proto is None:
                break
            try:
                copies = sim.copyPasteObjects([proto])
                handle = int(copies[0]) if isinstance(copies, (list, tuple)) else int(copies)
            except Exception:
                continue
            self._created_balloons.append(handle)
            try:
                sim.setObjectAlias(handle, f"balloon{index + 1}")
            except Exception:
                pass
            base = self._extra_balloon_position(index)
            sim.setObjectPosition(handle, base.tolist(), sim.handle_world)
            self.balloons[index] = handle
            self.pristine[index] = base.copy()
            self.original[index] = base.copy()
        # Hide any baked-in balloons beyond the requested count.
        for index in range(int(self.cfg.sim.balloons), 3):
            try:
                handle = sim.getObject(f"/balloon{index + 1}")
                pos = np.asarray(sim.getObjectPosition(handle, sim.handle_world), dtype=float)
                pos[2] = -10.0
                sim.setObjectPosition(handle, pos.tolist(), sim.handle_world)
            except Exception:
                pass
        for name in ("external", "mast", "tcp"):
            view = self.cfg.view(name)
            pose = self.camera_pose(name, self.gimbal.q)
            sensor = None
            if self.cfg.coppelia.use_scene_sensors:
                try:
                    sensor = int(sim.getObject(f"/visionSensor_{name}"))
                except Exception:
                    sensor = None
            if sensor is None:
                sensor = sim.createVisionSensor(
                    2 | 4, [view.width, view.height, 0, 0],
                    [0.05, 5.0, math.radians(view.fov_deg), 0.02, 0, 0, 0, 0, 0, 0, 0],
                )
                try:
                    sim.setObjectAlias(sensor, f"visionSensor_{name}")
                except Exception:
                    pass
            self.sensors[name] = sensor
            self.view_sensors[name] = sensor
            if self.cfg.coppelia.use_scene_sensors and view.kind == "fixed":
                # Manual pose edits in CoppeliaSim are the truth. Adopt the
                # scene matrix instead of overwriting it from config.
                try:
                    scene_pose = _sensor_matrix_to_pose(sim.getObjectMatrix(sensor, sim.handle_world))
                    self._scene_poses[name] = scene_pose
                except Exception:
                    sim.setObjectMatrix(sensor, _pose_to_sensor_matrix(pose), sim.handle_world)
            else:
                sim.setObjectMatrix(sensor, _pose_to_sensor_matrix(pose), sim.handle_world)
        # Laser shapes are baked into the scene (beam parented to laserBody);
        # reuse them when present so they always follow the TCP.
        try:
            self.laser_beam = int(sim.getObject("/robolloon_laser_beam"))
            self._scene_owned_laser = True
        except Exception:
            self._scene_owned_laser = False
        try:
            self.laser_spot = int(sim.getObject("/robolloon_laser_spot"))
        except Exception:
            pass
        if not self._scene_owned_laser:
            self._make_laser_shapes()
        else:
            # Park the beam in its holder frame until armed. It is parented
            # to laserBody, so world-position parking would break its offset.
            try:
                holder = sim.getObject("/base/pan/holder/tilt/laserBody")
                sim.setObjectMatrix(self.laser_beam, [1, 0, 0, 0.9, 0, 1, 0, 0, 0, 0, 1, 0], holder)
            except Exception:
                pass
        if sim.getSimulationState() == sim.simulation_stopped:
            sim.setStepping(True)
            self.stepping = True
            sim.startSimulation()
            self.started = True
            sim.step()
        else:
            # The user's simulator is already running. Take control of its
            # clock so our frames and its frames do not race. Sensors created
            # after the sim started need one explicit handle + step before
            # their first image is valid.
            sim.setStepping(True)
            self.stepping = True
            self.started = False
            for sensor in self.sensors.values():
                try:
                    sim.handleVisionSensor(sensor)
                except Exception:
                    pass
            try:
                sim.step()
            except Exception:
                pass

    def camera_pose(self, view: str, q: Sequence[float]) -> np.ndarray:
        if view in self._scene_poses:
            return self._scene_poses[view].copy()
        rig_view = self.cfg.view(view)
        if rig_view.kind == "fixed":
            return kin.look_at_pose(rig_view.position, rig_view.look_at)
        pose = kin.tool_pose(q, self.geo)
        position = pose[:3, 3] + pose[:3, :3] @ np.asarray(rig_view.offset)
        forward = pose[:3, :3] @ np.array([1.0, 0.0, 0.0])
        up = pose[:3, :3] @ np.array([0.0, 0.0, 1.0])
        return kin.look_at_pose(position, position + forward, up=up)

    def set_joints(self, q: Sequence[float]) -> None:
        self.gimbal.q = np.asarray(q, dtype=float)
        self.sim.setJointPosition(self.joints["pan"], float(q[0]))
        self.sim.setJointPosition(self.joints["tilt"], float(q[1]))

    def step(self, dt: float) -> None:
        self.t += float(dt)
        speed = math.radians(float(self.cfg.coppelia.motion_speed))
        amplitude = self.cfg.coppelia.motion_m
        for index, handle in self.balloons.items():
            if index in self.popped:
                continue
            base = self.original[index]
            phase = 0.7 * index + 0.3 * self.scene_id
            offset = np.array([
                amplitude * math.sin(speed * self.t + phase),
                amplitude * math.cos(0.7 * speed * self.t + phase),
                0.4 * amplitude * math.sin(0.5 * speed * self.t + phase),
            ])
            self.sim.setObjectPosition(handle, (base + offset).tolist(), self.sim.handle_world)
        if getattr(self, "laser_on", False):
            self._update_laser_visual()
        self.sim.step()

    def read(self, view: str = "external") -> np.ndarray:
        sensor = self.sensors[view]
        if self.cfg.view(view).kind == "tcp":
            pose = self.camera_pose(view, self.gimbal.q)
            self.sim.setObjectMatrix(sensor, _pose_to_sensor_matrix(pose), self.sim.handle_world)
        if getattr(self, "laser_on", False):
            self._update_laser_visual()
        config_view = self.cfg.view(view)
        data, resolution = self.sim.getVisionSensorImg(sensor)
        width, height = int(resolution[0]), int(resolution[1])
        frame = _image_from_bytes(data, width, height)
        if self.shot is not None:
            intrinsics = kin.camera_intrinsics(width, height, config_view.fov_deg)
            u, v, depth = kin.project(self.shot, self.camera_pose(view, self.gimbal.q), intrinsics)
            if depth > 0.0 and kin.in_image(u, v, width, height):
                cv2.circle(frame, (int(round(u)), int(round(v))), 4, (255, 255, 255), -1)
        return frame

    def depth(self, view: str = "external") -> np.ndarray | None:
        if not self.cfg.view(view).depth_enabled:
            return None
        data, resolution = self.sim.getVisionSensorDepth(self.sensors[view], 1)
        width, height = int(resolution[0]), int(resolution[1])
        return _depth_from_bytes(data, width, height)

    def balloon_centre(self, index: int) -> np.ndarray:
        return np.asarray(
            self.sim.getObjectPosition(self.balloons[int(index)], self.sim.handle_world),
            dtype=float,
        )

    def boxes(self, view: str = "external") -> list[dict]:
        config_view = self.cfg.view(view)
        pose = self.camera_pose(view, self.gimbal.q)
        intrinsics = kin.camera_intrinsics(config_view.width, config_view.height,
                                           config_view.fov_deg)
        out = []
        for index in self.balloons:
            if index in self.popped:
                continue
            centre = self.balloon_centre(index)
            u, v, depth = kin.project(centre, pose, intrinsics)
            if depth <= 0.05 or not kin.in_image(u, v, config_view.width, config_view.height):
                continue
            radius_px = float(intrinsics[0, 0]) * self.cfg.sim.balloon_radius / depth
            out.append({
                "id": int(index), "u": float(u), "v": float(v),
                "w": 2.0 * radius_px, "h": 2.0 * radius_px,
                "radius_px": radius_px, "center": centre.copy(),
            })
        return out

    def shot_hit(self, origin, direction):
        origin = np.asarray(origin, dtype=float)
        direction = np.asarray(direction, dtype=float)
        best = None
        for index in self.balloons:
            if index in self.popped:
                continue
            distance = _ray_sphere(origin, direction, self.balloon_centre(index),
                                   self.cfg.sim.balloon_radius)
            if distance is not None and (best is None or distance < best[0]):
                best = (distance, index)
        return None if best is None else best[1]

    def set_shot(self, origin, direction) -> None:
        origin = np.asarray(origin, dtype=float)
        direction = np.asarray(direction, dtype=float)
        self.laser_origin = origin.copy()
        self.laser_direction = direction.copy()
        hit = self.shot_hit(origin, direction)
        if hit is not None:
            distance = _ray_sphere(origin, direction, self.balloon_centre(hit),
                                   self.cfg.sim.balloon_radius)
            if distance is None:
                distance = float(np.linalg.norm(self.balloon_centre(hit) - origin))
            self.shot = origin + direction * distance
        else:
            plane = kin.intersect_plane(origin, direction, self.cfg.fusion.plane_x)
            self.shot = plane[1] if plane is not None else None
        # Move the spot object now, before the next sensor read, so the
        # rendered image actually contains it this frame.
        if getattr(self, "laser_spot", None) is not None and self.shot is not None:
            try:
                self.sim.setObjectPosition(
                    self.laser_spot, np.asarray(self.shot, dtype=float).tolist(), self.sim.handle_world
                )
            except Exception:
                pass

    def clear_shot(self) -> None:
        self.shot = None
        self.laser_origin = None
        self.laser_direction = None
        if getattr(self, "laser_spot", None) is not None:
            try:
                self.sim.setObjectPosition(self.laser_spot, [0.0, 0.0, -10.0], self.sim.handle_world)
            except Exception:
                pass

    def pop(self, index: int) -> None:
        index = int(index)
        self.popped.add(index)
        hidden = self.original[index].copy()
        hidden[2] = -10.0
        self.sim.setObjectPosition(self.balloons[index], hidden.tolist(), self.sim.handle_world)

    def _extra_balloon_position(self, index: int) -> np.ndarray:
        seed = int(self.cfg.sim.seed) + int(index) * 17 + int(self.scene_id) * 101
        rng = np.random.default_rng(seed)
        return np.array([
            float(rng.uniform(0.85, 1.25)),
            float(rng.uniform(-0.45, 0.45)),
            float(rng.uniform(0.25, 0.75)),
        ], dtype=float)

    def _make_laser_shapes(self) -> None:
        if not self.cfg.coppelia.show_laser or self.laser_beam is not None:
            return
        sim = self.sim
        try:
            beam = sim.createPrimitiveShape(sim.primitiveshape_cuboid, [1.6, 0.003, 0.003])
            sim.setObjectAlias(beam, "robolloon_laser_beam")
            sim.setObjectColor(beam, 0, 0, [1.0, 0.02, 0.02])
            try:
                holder = sim.getObject("/base/pan/holder/tilt/laserBody")
                sim.setObjectParent(beam, holder, False)
                sim.setObjectMatrix(beam, [1, 0, 0, 0.9, 0, 1, 0, 0, 0, 0, 1, 0], holder)
            except Exception:
                pass
            self.laser_beam = beam
        except Exception:
            self.laser_beam = None
        try:
            spot = sim.createPrimitiveShape(sim.primitiveshape_spheroid, [0.025, 0.025, 0.025])
            sim.setObjectAlias(spot, "robolloon_laser_spot")
            sim.setObjectColor(spot, 0, 0, [1.0, 1.0, 1.0])
            sim.setObjectPosition(spot, [0.0, 0.0, -10.0], sim.handle_world)
            self.laser_spot = spot
        except Exception:
            self.laser_spot = None

    def set_laser(self, on: bool) -> None:
        self.laser_on = bool(on)
        if not bool(on):
            self.clear_shot()

    def _update_laser_visual(self) -> None:
        if not self.cfg.coppelia.show_laser or not self.laser_on:
            return
        sim = self.sim
        # Beam is parented to laserBody in the scene, so it follows the TCP
        # automatically. Only the spot (world object) needs moving to the hit.
        if self.laser_spot is not None and self.shot is not None:
            try:
                sim.setObjectPosition(self.laser_spot, np.asarray(self.shot, dtype=float).tolist(), sim.handle_world)
            except Exception:
                pass

    def close(self) -> None:
        # Restore balloons first, while the API is still live.
        for index, handle in list(self.balloons.items()):
            if index >= 3 and hasattr(self, "_created_balloons") and handle in self._created_balloons:
                continue
            try:
                self.sim.setObjectPosition(handle, self.original[index].tolist(),
                                           self.sim.handle_world)
            except Exception:
                pass
        self.popped.clear()
        for handle in self.joints.values():
            try:
                self.sim.setJointPosition(handle, 0.0)
            except Exception:
                pass
        scene_owned = bool(getattr(self.cfg.coppelia, "use_scene_sensors", True))
        if not scene_owned:
            for sensor in list(self.sensors.values()):
                try:
                    self.sim.removeObjects([sensor])
                except Exception:
                    pass
            for extra in [getattr(self, "laser_beam", None), getattr(self, "laser_spot", None)]:
                if extra is not None:
                    try:
                        self.sim.removeObjects([extra])
                    except Exception:
                        pass
        else:
            # Scene-owned sensors/laser stay in the .ttt file. Park the spot
            # below the floor. The beam stays parented to laserBody at its
            # holder-relative pose so it always follows the TCP.
            try:
                if getattr(self, "laser_spot", None) is not None:
                    self.sim.setObjectPosition(self.laser_spot, [0.0, 0.0, -10.0], self.sim.handle_world)
            except Exception:
                pass
            try:
                if getattr(self, "laser_beam", None) is not None:
                    holder = self.sim.getObject("/base/pan/holder/tilt/laserBody")
                    self.sim.setObjectMatrix(self.laser_beam, [1, 0, 0, 0.9, 0, 1, 0, 0, 0, 0, 1, 0], holder)
            except Exception:
                pass
        self.sensors.clear()
        self.view_sensors.clear()
        self.laser_beam = None
        self.laser_spot = None
        for handle in list(getattr(self, "_created_balloons", [])):
            try:
                self.sim.removeObjects([handle])
            except Exception:
                pass
        if self.started and self.sim.getSimulationState() != self.sim.simulation_stopped:
            try:
                self.sim.stopSimulation(False)
            except Exception:
                pass
            self.started = False
        if self.stepping:
            try:
                self.sim.setStepping(False)
            except Exception:
                pass
            self.stepping = False
        try:
            self.client.socket.close(linger=0)
            self.client.context.term()
        except Exception:
            pass
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                pass
