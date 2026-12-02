"""Balloon detection: HSV baseline, YOLO adapter, detector dispatch.

The HSV detector is the ported, tested baseline from the archived CoppeliaSim
demo. It answers "what does classical colour vision get us" before any training,
and it gives the camera study a detector that is identical for every view.

The Ultralytics adapter lives here too, because it is only a thin translation
from YOLO boxes to ``Detection``. The post-processing confound is a known trap:
a default ``val`` uses ``conf=0.001``, ``iou=0.7`` and ``rect=True`` while
``predict`` uses other defaults, so two models can look different because of
settings rather than weights. Every call passes the same explicit values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    u: float
    v: float
    radius: float
    area: float
    conf: float = 1.0
    box: tuple[float, float, float, float] | None = None

    def centre(self) -> tuple[float, float]:
        return self.u, self.v

    def xyxy(self) -> tuple[float, float, float, float]:
        if self.box is not None:
            return self.box
        r = self.radius
        return (self.u - r, self.v - r, self.u + r, self.v + r)


def detect_balloons(frame: np.ndarray, min_area: float = 80.0,
                    min_circularity: float = 0.50) -> list[Detection]:
    if frame is None or frame.size == 0:
        return []
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 90, 40), (12, 255, 255))
    mask |= cv2.inRange(hsv, (168, 90, 40), (179, 255, 255))
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: list[Detection] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))
        if area < min_area or perimeter <= 0.0:
            continue
        if 4.0 * math.pi * area / (perimeter ** 2) < min_circularity:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            continue
        _, radius = cv2.minEnclosingCircle(contour)
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        x, y, w, h = cv2.boundingRect(contour)
        out.append(Detection(float(cx), float(cy), float(radius), area, 1.0,
                             (float(x), float(y), float(x + w), float(y + h))))
    return sorted(out, key=lambda d: (d.u, d.v))


def detect(frame: np.ndarray, mode: str = "hsv", model=None, conf: float = 0.35,
           iou: float = 0.5, imgsz: int = 640, nms: bool = True,
           rect: bool = False) -> list[Detection]:
    if mode == "hsv":
        return detect_balloons(frame)
    if mode == "yolo":
        if model is None:
            raise ValueError("yolo mode needs a model")
        return yolo_detections(model, frame, conf=conf, iou=iou, imgsz=imgsz,
                               nms=nms, rect=rect)
    raise ValueError(f"unknown detector mode {mode!r}")


def load_model(model_name: str = "yolo26n.pt"):
    """Load an Ultralytics model. Imported here so the HSV path never needs it."""
    from ultralytics import YOLO

    return YOLO(model_name)


def predict(model, frame: np.ndarray, conf: float, iou: float, imgsz: int = 640,
            nms: bool = True, rect: bool = False):
    return model.predict(frame, conf=float(conf), iou=float(iou), imgsz=int(imgsz),
                         nms=bool(nms), rect=bool(rect), verbose=False)


def yolo_detections(model, frame: np.ndarray, conf: float, iou: float, imgsz: int = 640,
                    nms: bool = True, rect: bool = False) -> list[Detection]:
    results = predict(model, frame, conf=conf, iou=iou, imgsz=imgsz, nms=nms, rect=rect)
    if not results:
        return []
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = np.asarray(boxes.xyxy.cpu(), dtype=float)
    scores = np.asarray(boxes.conf.cpu(), dtype=float)
    out: list[Detection] = []
    for box, score in zip(xyxy, scores):
        x1, y1, x2, y2 = box
        out.append(Detection(
            u=float((x1 + x2) / 2.0),
            v=float((y1 + y2) / 2.0),
            radius=float(max(x2 - x1, y2 - y1) / 2.0),
            area=float(max(0.0, x2 - x1) * max(0.0, y2 - y1)),
            conf=float(score),
            box=(float(x1), float(y1), float(x2), float(y2)),
        ))
    return sorted(out, key=lambda d: (d.u, d.v))
