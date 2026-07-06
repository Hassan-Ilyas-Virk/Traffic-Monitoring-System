"""Vehicle detection and tracking using YOLOv10 and OpenCV."""

import cv2
import numpy as np
import torch
from ultralytics import YOLO


# COCO class IDs for vehicles
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


class VehicleDetector:
    def __init__(self, model_path="yolov10n.pt", confidence=0.4):
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.device = 'mps' if torch.backends.mps.is_available() else None

    def detect(self, frame):
        """Run detection on a frame. Returns list of Detection dicts."""
        kwargs = {"conf": self.confidence, "verbose": False}
        if self.device:
            kwargs["device"] = self.device
        results = self.model(frame, **kwargs)[0]
        detections = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in VEHICLE_CLASSES:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append({
                "bbox": (x1, y1, x2, y2),
                "class_id": cls_id,
                "class_name": VEHICLE_CLASSES[cls_id],
                "confidence": float(box.conf[0]),
                "center": ((x1 + x2) // 2, (y1 + y2) // 2),
            })
        return detections


class VehicleTracker:
    """Simple centroid-based tracker using distance matching."""

    def __init__(self, max_disappeared=15, max_distance=80):
        self.next_id = 0
        self.objects = {}        # id -> centroid
        self.disappeared = {}    # id -> frames since last seen
        self.class_names = {}    # id -> class_name
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def update(self, detections):
        """Update tracker with new detections. Returns dict of id -> detection info."""
        if not detections:
            for obj_id in list(self.disappeared):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self._deregister(obj_id)
            return self._build_result()

        input_centroids = np.array([d["center"] for d in detections])

        if not self.objects:
            for i, det in enumerate(detections):
                self._register(det["center"], det["class_name"])
            return self._build_result()

        obj_ids = list(self.objects.keys())
        obj_centroids = np.array(list(self.objects.values()))

        # Compute distance matrix
        dist = np.linalg.norm(obj_centroids[:, None] - input_centroids[None, :], axis=2)

        # Greedy matching by minimum distance
        rows = dist.min(axis=1).argsort()
        cols = dist.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()
        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if dist[row, col] > self.max_distance:
                continue
            obj_id = obj_ids[row]
            self.objects[obj_id] = detections[col]["center"]
            self.class_names[obj_id] = detections[col]["class_name"]
            self.disappeared[obj_id] = 0
            used_rows.add(row)
            used_cols.add(col)

        # Handle unmatched existing objects
        for row in set(range(len(obj_ids))) - used_rows:
            obj_id = obj_ids[row]
            self.disappeared[obj_id] += 1
            if self.disappeared[obj_id] > self.max_disappeared:
                self._deregister(obj_id)

        # Register new detections
        for col in set(range(len(detections))) - used_cols:
            self._register(detections[col]["center"], detections[col]["class_name"])

        return self._build_result()

    def _register(self, centroid, class_name):
        self.objects[self.next_id] = centroid
        self.disappeared[self.next_id] = 0
        self.class_names[self.next_id] = class_name
        self.next_id += 1

    def _deregister(self, obj_id):
        del self.objects[obj_id]
        del self.disappeared[obj_id]
        del self.class_names[obj_id]

    def _build_result(self):
        return {
            obj_id: {"center": self.objects[obj_id], "class_name": self.class_names[obj_id]}
            for obj_id in self.objects
        }
