"""Vision-guided 2-DOF balloon demo for the CoppeliaSim scene in README.md.

Run outside CoppeliaSim: python balloon_robot.py
Camera convention: local +Z looks forward, local +X points left, +Y points up.
The controller uses RGB detections and a configured target plane. Only the
separate hit evaluator reads balloon poses, to implement virtual popping.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    u: float
    v: float
    radius: float
    area: float


def detect_balloons(frame: np.ndarray) -> list[Detection]:
    """Detect separate red silhouettes in an ordinary BGR image."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 100, 35), (12, 255, 255))
    mask |= cv2.inRange(hsv, (168, 100, 35), (179, 255, 255))
    kernel = np.ones((3, 3), dtype=np.uint8)
    # Repair thin dark cuts (labels/shading) before eroding small components.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))
        if area < 80 or perimeter <= 0:
            continue
        if 4 * math.pi * area / perimeter**2 < 0.50:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            continue
        _, radius = cv2.minEnclosingCircle(contour)
        result.append(Detection(moments["m10"] / moments["m00"],
                                moments["m01"] / moments["m00"],
                                float(radius), area))
    return sorted(result, key=lambda item: item.u)


def matrix34(values) -> np.ndarray:
    return np.asarray(values, dtype=float).reshape(3, 4)


@dataclass
class Camera:
    matrix: np.ndarray
    width: int
    height: int
    angle: float

    @property
    def focal(self) -> float:
        # CoppeliaSim's perspective angle belongs to the larger image dimension.
        return 0.5 * max(self.width, self.height) / math.tan(self.angle / 2)

    def pixel_to_plane(self, u: float, v: float, plane_x: float) -> np.ndarray:
        ray = np.array([-(u - (self.width - 1) / 2) / self.focal,
                        -(v - (self.height - 1) / 2) / self.focal, 1.0])
        direction = self.matrix[:, :3] @ ray
        origin = self.matrix[:, 3]
        if abs(direction[0]) < 1e-9:
            raise ValueError("Kamera gleda paralelno s ravni X = plane_x.")
        distance = (plane_x - origin[0]) / direction[0]
        if distance <= 0:
            raise ValueError("Ravan balona je iza kamere. Provjeri njenu orijentaciju.")
        return origin + distance * direction

    def project(self, point: np.ndarray) -> tuple[float, float] | None:
        local = self.matrix[:, :3].T @ (point - self.matrix[:, 3])
        if local[2] <= 1e-8:
            return None
        return ((self.width - 1) / 2 - self.focal * local[0] / local[2],
                (self.height - 1) / 2 - self.focal * local[1] / local[2])


@dataclass
class RobotGeometry:
    pan_origin: np.ndarray
    pan_rotation: np.ndarray
    pivot_height: float

    def aim_angles(self, point: np.ndarray) -> np.ndarray:
        local = self.pan_rotation.T @ (point - self.pan_origin)
        return np.array([math.atan2(local[1], local[0]),
                         math.atan2(local[2] - self.pivot_height,
                                    math.hypot(local[0], local[1]))])


def ray_ellipsoid(origin: np.ndarray, direction: np.ndarray,
                  transform: np.ndarray, center_local: np.ndarray,
                  radii: np.ndarray) -> float | None:
    """First positive ray intersection with a spherical/ellipsoidal balloon."""
    rotation = transform[:, :3]
    start = (rotation.T @ (origin - transform[:, 3]) - center_local) / radii
    vector = (rotation.T @ direction) / radii
    a = float(vector @ vector)
    b = 2 * float(start @ vector)
    c = float(start @ start) - 1
    discriminant = b * b - 4 * a * c
    if a <= 0 or discriminant < 0:
        return None
    root = math.sqrt(max(0.0, discriminant))
    positive = [t for t in ((-b - root) / (2 * a), (-b + root) / (2 * a))
                if t >= 0]
    return min(positive) if positive else None


def set_world_position(sim, handle: int, position) -> None:
    values = [float(value) for value in position]
    try:
        sim.setObjectPosition(handle, values, sim.handle_world)
    except Exception as new_error:
        # CoppeliaSim 4.x also has the older (handle, reference, position) order.
        try:
            sim.setObjectPosition(handle, sim.handle_world, values)
        except Exception:
            raise new_error


@dataclass
class BalloonState:
    handle: int
    name: str
    original_position: np.ndarray
    center_local: np.ndarray
    radii: np.ndarray
    popped: bool = False


class HitEvaluator:
    """Simulator-only ground truth. No balloon positions go to the controller."""

    def __init__(self, sim, balloons: list[BalloonState]):
        self.sim = sim
        self.balloons = balloons

    @property
    def remaining(self) -> int:
        return sum(not item.popped for item in self.balloons)

    def fire(self, origin: np.ndarray, direction: np.ndarray,
             maximum_distance: float = 5.0) -> str | None:
        intersections = []
        for item in self.balloons:
            if item.popped:
                continue
            transform = matrix34(self.sim.getObjectMatrix(item.handle, self.sim.handle_world))
            distance = ray_ellipsoid(origin, direction, transform,
                                     item.center_local, item.radii)
            if distance is not None and distance <= maximum_distance:
                intersections.append((distance, item))
        if not intersections:
            return None
        _, balloon = min(intersections, key=lambda entry: entry[0])
        # Hide a hit reversibly below the floor; never delete the user's shapes.
        hidden = balloon.original_position.copy()
        hidden[2] = -100.0
        set_world_position(self.sim, balloon.handle, hidden)
        balloon.popped = True
        return balloon.name

    def restore(self) -> None:
        failures = []
        for balloon in self.balloons:
            try:
                set_world_position(self.sim, balloon.handle, balloon.original_position)
                balloon.popped = False
            except Exception as error:
                failures.append(f"{balloon.name}: {error}")
        if failures:
            raise RuntimeError("Ne mogu vratiti sve balone: " + "; ".join(failures))


class Scene:
    def __init__(self, sim):
        self.sim = sim
        self.initial_joints: list[float] = []
        self.joints: list[int] = []
        self.drawing: int | None = None
        self.evaluator: HitEvaluator | None = None

    def prepare(self) -> None:
        sim = self.sim
        if sim.getSimulationState() != sim.simulation_stopped:
            raise RuntimeError("Prvo pritisni STOP u CoppeliaSimu, pa ponovo pokreni program.")
        paths = ["/base/pan", "/base/pan/holder/tilt"]
        self.joints = [self.object(path) for path in paths]
        self.sensor = self.object("/visionSensor")
        self.tip = self.object("/base/pan/holder/tilt/laserBody/laserTip")
        self.initial_joints = [float(sim.getJointPosition(h)) for h in self.joints]
        for handle in self.joints:
            mode = sim.getJointMode(handle)
            if isinstance(mode, (tuple, list)):
                mode = mode[0]
            if mode != sim.jointmode_kinematic:
                raise RuntimeError("Oba zgloba moraju imati Mode = Kinematic.")
        self.limits = []
        for handle in self.joints:
            cyclic, interval = sim.getJointInterval(handle)
            self.limits.append((-math.pi, math.pi) if cyclic else
                               (float(interval[0]), float(sum(interval))))
        for handle in self.joints:
            sim.setJointPosition(handle, 0.0)
        pan = matrix34(sim.getObjectMatrix(self.joints[0], sim.handle_world))
        tilt = matrix34(sim.getObjectMatrix(self.joints[1], sim.handle_world))
        tip = matrix34(sim.getObjectMatrix(self.tip, sim.handle_world))
        relative_pivot = pan[:, :3].T @ (tilt[:, 3] - pan[:, 3])
        relative_axis = pan[:, :3].T @ tilt[:, 2]
        relative_beam = pan[:, :3].T @ tip[:, 2]
        if (np.linalg.norm(relative_pivot[:2]) > 0.005 or
                not np.allclose(relative_axis, (0, -1, 0), atol=0.01) or
                not np.allclose(relative_beam, (1, 0, 0), atol=0.01)):
            raise RuntimeError("Ose odstupaju od blueprinta. Pri uglovima 0: tilt Alpha=90, "
                               "laserTip Beta=90, a centri zglobova trebaju biti jedan iznad drugog.")
        beam_offset = pan[:, :3].T @ (tip[:, 3] - tilt[:, 3])
        if np.linalg.norm(beam_offset[1:]) > 0.005:
            raise RuntimeError("laserTip mora biti na osi laserskog tijela kroz tilt zglob.")
        self.geometry = RobotGeometry(pan[:, 3], pan[:, :3], float(relative_pivot[2]))
        if not sim.getObjectInt32Param(self.sensor, sim.visionintparam_perspective_operation):
            raise RuntimeError("visionSensor mora koristiti perspektivnu projekciju.")
        if sim.getObjectInt32Param(self.sensor, sim.visionintparam_rgbignored):
            raise RuntimeError("Iskljuci Ignore RGB info na visionSensoru.")
        resolution = sim.getVisionSensorRes(self.sensor)
        self.camera = Camera(matrix34(sim.getObjectMatrix(self.sensor, sim.handle_world)),
                             int(resolution[0]), int(resolution[1]),
                             float(sim.getObjectFloatParam(self.sensor,
                                                           sim.visionfloatparam_perspective_angle)))
        balloons = []
        for name in ("balloon1", "balloon2", "balloon3"):
            handle = self.object("/" + name)
            minimum = np.array([sim.getObjectFloatParam(handle, getattr(sim, "objfloatparam_objbbox_min_" + axis))
                                for axis in "xyz"], dtype=float)
            maximum = np.array([sim.getObjectFloatParam(handle, getattr(sim, "objfloatparam_objbbox_max_" + axis))
                                for axis in "xyz"], dtype=float)
            radii = (maximum - minimum) / 2
            if np.any(radii <= 0):
                raise RuntimeError(f"{name} nema ispravnu velicinu.")
            balloons.append(BalloonState(handle, name,
                            np.array(sim.getObjectPosition(handle, sim.handle_world), dtype=float),
                            (minimum + maximum) / 2, radii))
        self.evaluator = HitEvaluator(sim, balloons)

    def object(self, path: str) -> int:
        try:
            return self.sim.getObject(path)
        except Exception as error:
            raise RuntimeError(f"Nedostaje objekat {path}. Provjeri naziv i hijerarhiju.") from error

    def image(self) -> np.ndarray:
        # Automatic sensors are refreshed by sim.step(); a specific sensor may
        # only be handled manually when its Explicit handling bit is enabled.
        if int(self.sim.getExplicitHandling(self.sensor)) & 1:
            self.sim.handleVisionSensor(self.sensor)
        data, (width, height) = self.sim.getVisionSensorImg(self.sensor)
        raw = np.frombuffer(bytes(data), dtype=np.uint8).reshape(height, width, 3)
        return cv2.flip(cv2.cvtColor(raw, cv2.COLOR_RGB2BGR), 0)

    def beam(self) -> tuple[np.ndarray, np.ndarray]:
        transform = matrix34(self.sim.getObjectMatrix(self.tip, self.sim.handle_world))
        direction = transform[:, 2]
        return transform[:, 3], direction / np.linalg.norm(direction)

    def draw_beam(self, origin: np.ndarray, direction: np.ndarray,
                  length: float = 1.5) -> None:
        if self.drawing is None:
            # Without drawing_painttag, the red line does not contaminate RGB detection.
            self.drawing = self.sim.addDrawingObject(self.sim.drawing_lines, 3.0,
                                0.0, self.sim.handle_world, 1, [1.0, 0.05, 0.05])
        self.sim.addDrawingObjectItem(self.drawing, None)
        self.sim.addDrawingObjectItem(self.drawing,
                                np.r_[origin, origin + length * direction].tolist())

    def clear_beam(self) -> None:
        if self.drawing is not None:
            self.sim.addDrawingObjectItem(self.drawing, None)

    def restore(self) -> None:
        failures = []
        if self.evaluator is not None:
            try:
                self.evaluator.restore()
            except Exception as error:
                failures.append(str(error))
        for handle, angle in zip(self.joints, self.initial_joints):
            try:
                self.sim.setJointPosition(handle, angle)
            except Exception as error:
                failures.append(str(error))
        if self.drawing is not None:
            try:
                self.sim.removeDrawingObject(self.drawing)
            except Exception as error:
                failures.append(str(error))
            self.drawing = None
        if failures:
            raise RuntimeError("Vrati scenu iz sacuvane datoteke ako nesto nedostaje. " + "; ".join(failures))


class Controller:
    def __init__(self, scene: Scene, plane_x: float = 1.0):
        self.scene = scene
        self.plane_x = plane_x
        self.speed = math.radians(35.0)
        self.tolerance = math.radians(0.25)
        self.dwell = 0.45
        self.reset_state()

    def reset_state(self) -> None:
        self.lock: Detection | None = None
        self.settled = 0.0
        self.cooldown = 0.0
        self.shots = 0
        self.hits = 0
        self.elapsed = 0.0
        self.status = "TRAZIM BALONE"
        self.last_result = ""
        self.target: np.ndarray | None = None

    def update(self, frame: np.ndarray, dt: float) -> list[Detection]:
        scene = self.scene
        detections = detect_balloons(frame)
        if scene.evaluator.remaining == 0:
            scene.clear_beam()
            self.status = "GOTOVO - R: ponovo, Q: izlaz"
            self.lock = None
            return detections
        self.elapsed += dt
        self.cooldown = max(0.0, self.cooldown - dt)
        if self.cooldown > 0:
            return detections
        if not detections:
            self.lock = None
            self.settled = 0.0
            self.status = "NEMA CRVENIH BALONA U SLICI"
            scene.clear_beam()
            return detections
        target = detections[0]
        if self.lock is not None:
            nearest = min(detections, key=lambda d: math.hypot(d.u - self.lock.u, d.v - self.lock.v))
            if math.hypot(nearest.u - self.lock.u, nearest.v - self.lock.v) < 50:
                target = nearest
            else:
                self.settled = 0.0
        self.lock = target
        self.target = scene.camera.pixel_to_plane(target.u, target.v, self.plane_x)
        desired = scene.geometry.aim_angles(self.target)
        if any(not (lo - 1e-6 <= value <= hi + 1e-6)
               for value, (lo, hi) in zip(desired, scene.limits)):
            self.status = "META IZVAN GRANICA ZGLOBOVA"
            self.settled = 0.0
            scene.clear_beam()
            return detections
        current = np.array([scene.sim.getJointPosition(h) for h in scene.joints])
        command = current + np.clip(desired - current, -self.speed * dt, self.speed * dt)
        for handle, angle in zip(scene.joints, command):
            scene.sim.setJointPosition(handle, float(angle))
        origin, direction = scene.beam()
        scene.draw_beam(origin, direction)
        if np.max(np.abs(desired - command)) <= self.tolerance:
            self.settled += dt
            self.status = "CILJAM - STABILIZACIJA"
        else:
            self.settled = 0.0
            self.status = "POMICEM ZGLOBOVE"
        if self.settled >= self.dwell:
            self.shots += 1
            hit = scene.evaluator.fire(origin, direction)
            if hit is not None:
                self.hits += 1
                self.last_result = f"POGODAK: {hit}"
            else:
                self.last_result = "PROMASAJ: provjeri kalibraciju i ravan X"
            print(f"[{self.elapsed:5.2f} s] {self.last_result}", flush=True)
            self.status = self.last_result
            self.lock = None
            self.settled = 0.0
            self.cooldown = 0.35
        return detections

    def annotate(self, frame: np.ndarray, detections: list[Detection], paused: bool) -> np.ndarray:
        output = frame.copy()
        for detection in detections:
            center = (round(detection.u), round(detection.v))
            cv2.circle(output, center, round(detection.radius) + 3, (80, 220, 80), 2)
            cv2.drawMarker(output, center, (80, 220, 80), cv2.MARKER_CROSS, 10, 1)
        if self.lock is not None:
            center = (round(self.lock.u), round(self.lock.v))
            cv2.circle(output, center, round(self.lock.radius) + 6, (0, 220, 255), 2)
        origin, direction = self.scene.beam()
        if abs(direction[0]) > 1e-8:
            distance = (self.plane_x - origin[0]) / direction[0]
            if distance > 0:
                pixel = self.scene.camera.project(origin + distance * direction)
                if pixel is not None and -100 < pixel[0] < output.shape[1] + 100 and -100 < pixel[1] < output.shape[0] + 100:
                    cv2.drawMarker(output, (round(pixel[0]), round(pixel[1])),
                                   (255, 255, 0), cv2.MARKER_TILTED_CROSS, 18, 2)
        angles = [math.degrees(self.scene.sim.getJointPosition(h)) for h in self.scene.joints]
        lines = ["PAUZA" if paused else self.status,
                 f"Pogoci: {self.hits}/3   Pokusaji: {self.shots}   Vrijeme: {self.elapsed:.1f} s",
                 f"Pan: {angles[0]:.1f} deg   Tilt: {angles[1]:.1f} deg",
                 "SPACE: pauza   R: ponovo   Q/ESC: izlaz"]
        cv2.rectangle(output, (0, 0), (output.shape[1], 98), (25, 25, 25), -1)
        for row, text in enumerate(lines):
            cv2.putText(output, text, (10, 20 + row * 23), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48, (240, 240, 240), 1, cv2.LINE_AA)
        return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", default=23000, type=int)
    parser.add_argument("--plane-x", default=1.0, type=float,
                        help="Poznata X-koordinata ravni centara balona, u metrima.")
    args = parser.parse_args()
    from coppeliasim_zmqremoteapi_client import RemoteAPIClient
    import zmq

    print(f"Povezujem se na CoppeliaSim {args.host}:{args.port}...", flush=True)
    client = RemoteAPIClient(host=args.host, port=args.port)
    client.socket.setsockopt(zmq.RCVTIMEO, 8000)
    client.socket.setsockopt(zmq.SNDTIMEO, 8000)
    client.socket.setsockopt(zmq.LINGER, 0)
    scene = None
    sim = None
    started = False
    stepping = False
    exit_code = 0
    try:
        sim = client.require("sim")
        scene = Scene(sim)
        scene.prepare()
        controller = Controller(scene, args.plane_x)
        sim.setStepping(True)
        stepping = True
        sim.startSimulation()
        started = True
        sim.step()
        dt = float(sim.getSimulationTimeStep())
        window = "Balloon Robot - Computer Vision"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 800, 600)
        paused = False
        print("Povezano. SPACE: pauza; R: ponovo; Q ili ESC: izlaz.", flush=True)
        while sim.getSimulationState() != sim.simulation_stopped:
            wall_start = time.monotonic()
            frame = scene.image()
            detections = detect_balloons(frame) if paused else controller.update(frame, dt)
            cv2.imshow(window, controller.annotate(frame, detections, paused))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                paused = not paused
            if key in (ord("r"), ord("R")):
                scene.evaluator.restore()
                for handle in scene.joints:
                    sim.setJointPosition(handle, 0.0)
                scene.clear_beam()
                controller.reset_state()
                paused = False
            if not paused:
                sim.step()
            # Match the kinematic demo approximately to real time.
            time.sleep(max(0.0, min(dt, dt - (time.monotonic() - wall_start))))
        print(f"Rezultat: {controller.hits}/3 pogodaka, {controller.shots} pokusaja.")
    except KeyboardInterrupt:
        print("Zaustavljeno.")
    except zmq.error.Again:
        print("\nNema odgovora iz CoppeliaSima. Provjeri da je aplikacija otvorena "
              "i da radi dodatak ZMQ remote API na portu 23000.", file=sys.stderr)
        exit_code = 1
        # A timed-out REQ socket cannot perform further API cleanup.
        sim = None
    except Exception as error:
        print(f"\nGRESKA: {error}", file=sys.stderr)
        exit_code = 1
    finally:
        if sim is not None:
            try:
                if started:
                    sim.stopSimulation()
                if stepping:
                    sim.setStepping(False)
                if started:
                    deadline = time.monotonic() + 3
                    while sim.getSimulationState() != sim.simulation_stopped and time.monotonic() < deadline:
                        time.sleep(0.03)
                if scene is not None:
                    scene.restore()
            except Exception as error:
                print(f"Napomena pri vracanju scene: {error}", file=sys.stderr)
                exit_code = 1
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
        client.socket.close(linger=0)
        client.context.term()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
