"""Live dashboard overlay for the traffic monitoring system."""

import cv2
import time


# Colors (BGR)
GREEN = (0, 200, 0)
RED = (0, 0, 220)
BLUE = (220, 140, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
YELLOW = (0, 230, 255)
CYAN = (255, 220, 0)

CLASS_COLORS = {
    "car": GREEN,
    "truck": RED,
    "bus": BLUE,
    "motorcycle": YELLOW,
}


class Dashboard:
    def __init__(self):
        self.fps_history = []
        self.last_time = time.time()

    def compute_fps(self):
        now = time.time()
        dt = now - self.last_time
        self.last_time = now
        fps = 1.0 / dt if dt > 0 else 0
        self.fps_history.append(fps)
        if len(self.fps_history) > 30:
            self.fps_history.pop(0)
        return sum(self.fps_history) / len(self.fps_history)

    def draw(self, frame, detections, tracked_objects, counts, line_y, newly_crossed):
        """Draw all overlays on the frame."""
        h, w = frame.shape[:2]
        avg_fps = self.compute_fps()

        # Draw counting line
        line_color = CYAN if newly_crossed else GREEN
        cv2.line(frame, (0, line_y), (w, line_y), line_color, 2)
        cv2.putText(frame, "COUNTING LINE", (10, line_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, line_color, 1)

        # Draw detections with bounding boxes
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            color = CLASS_COLORS.get(det["class_name"], WHITE)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Draw tracked object IDs
        for track_id, info in tracked_objects.items():
            cx, cy = info["center"]
            color = CLASS_COLORS.get(info["class_name"], WHITE)
            label = f"#{track_id} {info['class_name']}"
            cv2.putText(frame, label, (cx - 30, cy - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            cv2.circle(frame, (cx, cy), 4, color, -1)

        # Flash effect for newly crossed vehicles
        for track_id in newly_crossed:
            if track_id in tracked_objects:
                cx, cy = tracked_objects[track_id]["center"]
                cv2.circle(frame, (cx, cy), 20, CYAN, 3)

        # Dashboard panel
        self._draw_panel(frame, counts, avg_fps)

        return frame

    def _draw_panel(self, frame, counts, fps):
        h, w = frame.shape[:2]
        panel_w, panel_h = 260, 180
        x0, y0 = w - panel_w - 10, 10

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), BLACK, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), CYAN, 1)

        # Title
        cv2.putText(frame, "TRAFFIC MONITOR", (x0 + 40, y0 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, CYAN, 2)

        # FPS
        fps_color = GREEN if fps >= 25 else YELLOW if fps >= 15 else RED
        cv2.putText(frame, f"FPS: {fps:.1f}", (x0 + 15, y0 + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, fps_color, 1)

        # Vehicle counts
        y_offset = y0 + 75
        for cls_name in ["car", "truck", "bus", "motorcycle"]:
            count = counts.get(cls_name, 0)
            color = CLASS_COLORS.get(cls_name, WHITE)
            cv2.putText(frame, f"{cls_name.capitalize()}: {count}",
                        (x0 + 15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            y_offset += 22

        # Total
        cv2.putText(frame, f"Total: {counts.get('total', 0)}",
                    (x0 + 15, y_offset + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
