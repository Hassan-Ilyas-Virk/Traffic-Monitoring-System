"""
Real-Time Traffic Monitoring System
====================================
Vehicle detection, tracking, and counting using YOLOv10 and OpenCV.
Metal GPU-accelerated inference for real-time performance.

Usage:
    python main.py                          # webcam
    python main.py --source video.mp4       # video file
    python main.py --source rtsp://...      # RTSP stream
    python main.py --model yolov10s.pt      # use a different model
"""

import argparse
import cv2
import sys
import time

from detector import VehicleDetector, VehicleTracker
from counter import VehicleCounter
from dashboard import Dashboard


def parse_args():
    parser = argparse.ArgumentParser(description="Real-Time Traffic Monitoring System")
    parser.add_argument("--source", default="0",
                        help="Video source: camera index, file path, or stream URL (default: 0)")
    parser.add_argument("--model", default="yolov10n.pt",
                        help="YOLOv10 model path (default: yolov10n.pt)")
    parser.add_argument("--confidence", type=float, default=0.4,
                        help="Detection confidence threshold (default: 0.4)")
    parser.add_argument("--line-ratio", type=float, default=0.6,
                        help="Counting line position as ratio of frame height (default: 0.6)")
    parser.add_argument("--direction", choices=["up", "down", "both"], default="down",
                        help="Counting direction (default: down)")
    parser.add_argument("--output", default=None,
                        help="Save output video to file")
    parser.add_argument("--no-display", action="store_true",
                        help="Run without display window (headless mode)")
    return parser.parse_args()


def main():
    args = parse_args()

    # Parse source
    source = int(args.source) if args.source.isdigit() else args.source

    # Open video capture
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Cannot open video source '{args.source}'")
        sys.exit(1)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_time = 1.0 / fps

    # Initialize components
    detector = VehicleDetector(model_path=args.model, confidence=args.confidence)
    tracker = VehicleTracker()
    line_y = int(frame_h * args.line_ratio)
    counter = VehicleCounter(line_y=line_y, direction=args.direction)
    dashboard = Dashboard()

    print(f"Source: {args.source} ({frame_w}x{frame_h} @ {fps:.0f} FPS)")
    print(f"Model: {args.model} | Confidence: {args.confidence}")
    print(f"YOLO device: {detector.device or 'cpu'}")
    print(f"Counting line at {args.line_ratio:.0%} of frame height | Direction: {args.direction}")
    print("Press 'q' to quit\n")

    # Video writer at source FPS
    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps, (frame_w, frame_h))

    frame_count = 0
    try:
        while True:
            t0 = time.perf_counter()

            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # Detect vehicles
            detections = detector.detect(frame)

            # Update tracker
            tracked = tracker.update(detections)

            # Update counter
            newly_crossed = counter.update(tracked)
            counts = counter.get_counts()

            # Draw dashboard
            frame = dashboard.draw(frame, detections, tracked, counts, line_y, newly_crossed)

            # Output
            if writer:
                writer.write(frame)

            if not args.no_display:
                cv2.imshow("Traffic Monitor", frame)
                elapsed = time.perf_counter() - t0
                wait_ms = max(1, int((frame_time - elapsed) * 1000))
                if cv2.waitKey(wait_ms) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        pass
    finally:
        # Print final counts
        final = counter.get_counts()
        print(f"\n--- Final Counts (over {frame_count} frames) ---")
        for k, v in final.items():
            print(f"  {k.capitalize():>12}: {v}")

        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
