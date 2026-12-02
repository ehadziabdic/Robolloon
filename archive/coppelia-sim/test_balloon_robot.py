"""Offline functional checks; an actual CoppeliaSim instance is not required."""
import contextlib
import io
import math
import unittest

import cv2
import numpy as np

from balloon_robot import Camera, Controller, Scene, detect_balloons, ray_ellipsoid

cv2.setNumThreads(1)


def rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


class SyntheticSimulator:
    """Forward kinematics, independent pinhole rendering and minimal scene API."""
    handle_world = -1
    simulation_stopped = 0
    jointmode_kinematic = 1
    visionintparam_perspective_operation = "perspective"
    visionintparam_rgbignored = "ignore_rgb"
    visionfloatparam_perspective_angle = "fov"
    drawing_lines = 1

    def __init__(self, rotation=None, origin=None):
        self.paths = {
            "/base/pan": 1,
            "/base/pan/holder/tilt": 2,
            "/base/pan/holder/tilt/laserBody/laserTip": 3,
            "/visionSensor": 4,
            "/balloon1": 5, "/balloon2": 6, "/balloon3": 7,
        }
        self.angles = {1: math.radians(7), 2: math.radians(-3)}
        self.root_rotation = np.eye(3) if rotation is None else rotation
        self.root_origin = np.zeros(3) if origin is None else np.asarray(origin)
        self.positions = {5: np.array([1.0, -0.25, 0.30]),
                          6: np.array([1.0, 0.0, 0.45]),
                          7: np.array([1.0, 0.25, 0.60])}
        for axis in "xyz":
            setattr(self, "objfloatparam_objbbox_min_" + axis, "min_" + axis)
            setattr(self, "objfloatparam_objbbox_max_" + axis, "max_" + axis)

    def getObject(self, path):
        return self.paths[path]

    def getSimulationState(self):
        return 0

    def getJointPosition(self, handle):
        return self.angles[handle]

    def setJointPosition(self, handle, angle):
        self.angles[handle] = float(angle)

    def getJointMode(self, handle):
        return 1

    def getJointInterval(self, handle):
        return False, [-math.pi / 2, math.pi] if handle == 1 else [-math.pi / 4, math.pi / 2]

    def transform(self, handle):
        pan, tilt = self.angles[1], self.angles[2]
        if handle == 1:
            rotation = self.root_rotation @ rz(pan)
            position = self.root_origin + self.root_rotation @ np.array([0.0, 0.0, 0.05])
        elif handle == 2:
            rotation = self.root_rotation @ rz(pan) @ rx(math.pi / 2) @ rz(tilt)
            position = self.root_origin + self.root_rotation @ np.array([0.0, 0.0, 0.20])
        elif handle == 3:
            arm = self.root_rotation @ rz(pan) @ ry(-tilt)
            rotation = arm @ ry(math.pi / 2)
            position = self.root_origin + self.root_rotation @ np.array([0.0, 0.0, 0.20]) + arm @ np.array([0.2, 0.0, 0.0])
        elif handle == 4:
            rotation = rx(math.pi / 2) @ ry(math.pi / 2)
            position = np.array([-0.30, 0.0, 0.40])
        else:
            rotation, position = np.eye(3), self.positions[handle]
        return np.column_stack((rotation, position))

    def getObjectMatrix(self, handle, reference=-1):
        return self.transform(handle).ravel().tolist()

    def getObjectPosition(self, handle, reference=-1):
        return self.positions[handle].tolist()

    def setObjectPosition(self, handle, position, reference=-1):
        self.positions[handle] = np.asarray(position, dtype=float)

    def getObjectInt32Param(self, handle, parameter):
        return 1 if parameter == "perspective" else 0

    def getObjectFloatParam(self, handle, parameter):
        if parameter == "fov":
            return math.pi / 3
        return -0.06 if parameter.startswith("min_") else 0.06

    def getVisionSensorRes(self, handle):
        return [640, 480]

    def handleVisionSensor(self, handle):
        return None

    def getVisionSensorImg(self, handle):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        camera = self.transform(4)
        focal = 320 / math.tan(math.pi / 6)
        for position in self.positions.values():
            coordinates = camera[:, :3].T @ (position - camera[:, 3])
            x, y, z = coordinates
            if z <= 0:
                continue
            u, v = round(319.5 - focal * x / z), round(239.5 - focal * y / z)
            radius = round(focal * 0.06 / z)
            if -radius < u < 640 + radius and -radius < v < 480 + radius:
                cv2.circle(frame, (u, v), radius, (0, 0, 230), -1)
        raw = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)[::-1].copy()
        return raw.tobytes(), [640, 480]

    def addDrawingObject(self, *args):
        return 100

    def addDrawingObjectItem(self, *args):
        return None

    def removeDrawingObject(self, *args):
        return None


class RobotTests(unittest.TestCase):
    def test_small_balloons_with_dark_text_are_still_detected(self):
        frame = np.zeros((130, 200, 3), dtype=np.uint8)
        for x, y in [(40, 35), (95, 65), (155, 95)]:
            cv2.circle(frame, (x, y), 11, (0, 0, 220), -1)
            cv2.putText(frame, "b1", (x - 8, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.30, (0, 0, 0), 1)
        self.assertEqual(len(detect_balloons(frame)), 3)

    def test_closed_loop_three_hits_and_restoration(self):
        sim = SyntheticSimulator()
        original_positions = {h: p.copy() for h, p in sim.positions.items()}
        original_angles = dict(sim.angles)
        scene = Scene(sim)
        scene.prepare()
        self.assertEqual(len(detect_balloons(scene.image())), 3)
        controller = Controller(scene)
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(400):
                controller.update(scene.image(), 0.05)
                if scene.evaluator.remaining == 0:
                    break
        self.assertEqual(controller.hits, 3)
        self.assertEqual(controller.shots, 3)
        self.assertEqual(len(detect_balloons(scene.image())), 0)
        scene.restore()
        self.assertEqual(len(detect_balloons(scene.image())), 3)
        for handle, position in original_positions.items():
            np.testing.assert_allclose(sim.positions[handle], position)
        self.assertEqual(sim.angles, original_angles)

    def test_camera_plane_reconstruction_uses_correct_image_signs(self):
        camera = Camera(np.column_stack((rx(math.pi / 2) @ ry(math.pi / 2),
                                         [-0.3, 0.0, 0.4])), 640, 480, math.pi / 3)
        # Independent analytic pixel coordinates for the three blueprint centers.
        focal = 320 / math.tan(math.pi / 6)
        for y, z in [(-0.25, 0.30), (0, 0.45), (0.25, 0.60)]:
            u = 319.5 - focal * y / 1.3
            v = 239.5 - focal * (z - 0.4) / 1.3
            result = camera.pixel_to_plane(u, v, 1.0)
            np.testing.assert_allclose(result, [1.0, y, z], atol=1e-10)

    def test_rotated_robot_can_aim_at_world_target(self):
        sim = SyntheticSimulator(rotation=rz(0.4), origin=[0.03, -0.02, 0.01])
        scene = Scene(sim)
        scene.prepare()
        target = np.array([1.0, -0.25, 0.30])
        desired = scene.geometry.aim_angles(target)
        for handle, angle in zip(scene.joints, desired):
            sim.setJointPosition(handle, angle)
        origin, direction = scene.beam()
        distance = np.linalg.norm(np.cross(target - origin, direction))
        self.assertLess(distance, 1e-10)
        self.assertGreater(float((target - origin) @ direction), 0)

    def test_wrong_plane_orientation_is_reported(self):
        camera = Camera(np.column_stack((np.eye(3), [0.0, 0.0, 0.0])),
                        640, 480, math.pi / 3)
        with self.assertRaisesRegex(ValueError, "paralelno"):
            camera.pixel_to_plane(319.5, 239.5, 1.0)

    def test_no_target_does_not_fire(self):
        scene = Scene(SyntheticSimulator())
        scene.prepare()
        controller = Controller(scene)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        for _ in range(20):
            controller.update(frame, 0.05)
        self.assertEqual(controller.shots, 0)

    def test_ellipsoid_intersection_handles_miss_and_behind(self):
        transform = np.column_stack((rz(0.5), [1.0, 0.0, 0.0]))
        radii = np.array([0.1, 0.2, 0.1])
        forward = np.array([1.0, 0.0, 0.0])
        self.assertIsNotNone(ray_ellipsoid(np.zeros(3), forward, transform, np.zeros(3), radii))
        self.assertIsNone(ray_ellipsoid(np.array([0.0, 0.5, 0.0]), forward, transform, np.zeros(3), radii))
        self.assertIsNone(ray_ellipsoid(np.zeros(3), -forward, transform, np.zeros(3), radii))


if __name__ == "__main__":
    unittest.main()
