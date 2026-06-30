"""Vehicle counting using line-crossing detection."""


class VehicleCounter:
    """Counts vehicles crossing a horizontal counting line."""

    def __init__(self, line_y, direction="down", margin=10):
        """
        Args:
            line_y: Y-coordinate of the counting line.
            direction: "down" counts objects moving downward, "up" for upward, "both" for either.
            margin: Pixel margin around the line for crossing detection.
        """
        self.line_y = line_y
        self.direction = direction
        self.margin = margin
        self.prev_positions = {}  # track_id -> previous y
        self.counted_ids = set()
        self.counts = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0, "total": 0}

    def update(self, tracked_objects):
        """
        Update counts based on tracked object positions.

        Args:
            tracked_objects: dict of track_id -> {"center": (x, y), "class_name": str}

        Returns:
            List of track_ids that crossed the line this frame.
        """
        newly_crossed = []

        for track_id, info in tracked_objects.items():
            cy = info["center"][1]
            class_name = info["class_name"]

            if track_id in self.counted_ids:
                self.prev_positions[track_id] = cy
                continue

            if track_id in self.prev_positions:
                prev_y = self.prev_positions[track_id]
                crossed = False

                if self.direction == "down":
                    crossed = prev_y < self.line_y and cy >= self.line_y
                elif self.direction == "up":
                    crossed = prev_y > self.line_y and cy <= self.line_y
                elif self.direction == "both":
                    crossed = (
                        (prev_y < self.line_y and cy >= self.line_y)
                        or (prev_y > self.line_y and cy <= self.line_y)
                    )

                if crossed:
                    self.counted_ids.add(track_id)
                    self.counts[class_name] = self.counts.get(class_name, 0) + 1
                    self.counts["total"] += 1
                    newly_crossed.append(track_id)

            self.prev_positions[track_id] = cy

        # Clean up old tracks
        active_ids = set(tracked_objects.keys())
        stale = set(self.prev_positions.keys()) - active_ids
        for sid in stale:
            del self.prev_positions[sid]

        return newly_crossed

    def get_counts(self):
        return dict(self.counts)
