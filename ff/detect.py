"""Detectors: YoloDetector (optional extra) | MotionDetector (CPU path).

Both are callables: detector(frame) -> list[Detection]. The motion
detector is deliberately dependency-light (MOG2 background subtraction)
so the core path runs on base requirements only — see AGENTS.md
invariant 4. Its person/vehicle split is a crude size/aspect heuristic;
use YOLO on real footage.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    box: tuple           # x, y, w, h (px)
    label: str           # "person" | "vehicle"
    conf: float = 1.0

    @property
    def centre(self):
        x, y, w, h = self.box
        return np.array([x + w / 2.0, y + h / 2.0])


class MotionDetector:
    """MOG2 background subtraction -> contour boxes.

    Static cameras only. A slow learning rate keeps briefly-stationary
    objects in the foreground long enough for the tracker's object
    permanence to take over.
    """

    def __init__(self, min_area=90, history=400, var_threshold=24,
                 learning_rate=0.005, person_max_area=1500,
                 person_min_aspect=1.3, warmup_frames=10,
                 merge_gap_px=6):
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold,
            detectShadows=False)
        self.min_area = min_area
        self.learning_rate = learning_rate
        self.person_max_area = person_max_area
        self.person_min_aspect = person_min_aspect
        self.warmup_frames = warmup_frames
        self.merge_gap_px = merge_gap_px
        self._kernel = np.ones((3, 3), np.uint8)
        self._seen = 0

    @staticmethod
    def _merge(boxes, gap):
        """Union boxes that overlap once inflated by `gap` px — one
        object often fragments into several contours."""
        boxes = [list(b) for b in boxes]
        merged = True
        while merged:
            merged = False
            out = []
            while boxes:
                x, y, w, h = boxes.pop()
                for o in out:
                    ox, oy, ow, oh = o
                    if (x - gap < ox + ow + gap and
                            ox - gap < x + w + gap and
                            y - gap < oy + oh + gap and
                            oy - gap < y + h + gap):
                        nx, ny = min(x, ox), min(y, oy)
                        o[0], o[1] = nx, ny
                        o[2] = max(x + w, ox + ow) - nx
                        o[3] = max(y + h, oy + oh) - ny
                        merged = True
                        break
                else:
                    out.append([x, y, w, h])
            boxes = out
        return [tuple(b) for b in boxes]

    def __call__(self, frame):
        mask = self.bg.apply(frame, learningRate=self.learning_rate)
        self._seen += 1
        if self._seen <= self.warmup_frames:
            return []  # background model still settling
        mask = cv2.dilate(mask, self._kernel, iterations=2)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        boxes = [cv2.boundingRect(c) for c in cnts]
        boxes = self._merge([b for b in boxes
                             if b[2] * b[3] >= self.min_area],
                            self.merge_gap_px)
        dets = []
        for x, y, w, h in boxes:
            person = (h > self.person_min_aspect * w
                      and w * h < self.person_max_area)
            dets.append(Detection((x, y, w, h),
                                  "person" if person else "vehicle", 0.8))
        return dets


class YoloDetector:
    """Ultralytics YOLO behind a lazy import (heavy optional extra)."""

    # COCO ids -> FutureFrame labels
    LABELS = {0: "person", 1: "vehicle", 2: "vehicle", 3: "vehicle",
              5: "vehicle", 6: "vehicle", 7: "vehicle"}

    def __init__(self, model_path="yolov8n.pt", conf=0.35, device=None,
                 imgsz=None):
        from ultralytics import YOLO  # noqa: lazy — optional dependency
        self.model = YOLO(model_path)
        self.conf = conf
        self.device = device
        self.imgsz = imgsz

    def __call__(self, frame):
        kwargs = {"imgsz": self.imgsz} if self.imgsz else {}
        res = self.model.predict(frame, conf=self.conf,
                                 device=self.device, verbose=False,
                                 **kwargs)[0]
        dets = []
        for b in res.boxes:
            cls = int(b.cls[0])
            if cls not in self.LABELS:
                continue
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
            dets.append(Detection(
                (int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                self.LABELS[cls], float(b.conf[0])))
        return dets
