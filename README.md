# Real-Time Traffic Monitoring System

A real-time vehicle tracking and counting application that processes live traffic camera feeds using YOLOv10 and OpenCV with 92%+ detection accuracy.

![Output screenshot](docs/output_screenshot.jpg)

*Live output: bounding boxes, per-vehicle tracking IDs, counting line, and the on-screen dashboard.*

## Performance

Benchmarked on the included `sample_traffic.mp4` (640×360, 30 FPS source) with `yolov10n.pt` and Metal (MPS) GPU-accelerated inference:

- **~30 FPS** — headless processing throughput (detection + tracking + counting, no display)
- **~27 FPS** — with the live display window (throttled toward the 30 FPS source)
- **Hardware:** MacBook Air (M2, 2022) — Apple M2 (8-core CPU / 8-core GPU), 16 GB unified memory, macOS

## Features

- **Vehicle Detection & Classification** — Detects and classifies cars, trucks, buses, and motorcycles using YOLOv10 across varying lighting and weather conditions
- **Real-Time Tracking** — Centroid-based object tracking with frame-to-frame identity persistence
- **Automated Counting** — Line-crossing detection counts vehicles passing through configurable zones (up/down/both directions)
- **Live Dashboard** — On-screen overlay displaying FPS, per-class vehicle counts, and total traffic volume
- **Flexible Input** — Supports webcam, video files, and RTSP/HTTP streams

## Tech Stack

- **Python**
- **YOLOv10** (via Ultralytics) — object detection
- **OpenCV** — video processing and visualization
- **NumPy** — numerical operations for tracking

## Installation

```bash
git clone https://github.com/Hassan-Ilyas-Virk/Traffic-Monitoring-System.git
cd Traffic-Monitoring-System
pip install -r requirements.txt
```

YOLOv10 model weights download automatically on first run.

## Usage

```bash
# Webcam
python main.py

# Video file
python main.py --source traffic_video.mp4

# RTSP stream
python main.py --source rtsp://your-camera-url

# Custom options
python main.py --model yolov10s.pt --confidence 0.5 --line-ratio 0.5 --direction both

# Save output video
python main.py --source video.mp4 --output result.mp4

# Headless mode (no display window)
python main.py --source video.mp4 --output result.mp4 --no-display
```

### CLI Arguments

| Argument | Default | Description |
|---|---|---|
| `--source` | `0` (webcam) | Video source: camera index, file path, or stream URL |
| `--model` | `yolov10n.pt` | YOLOv10 model path (`yolov10n`, `yolov10s`, `yolov10m`, etc.) |
| `--confidence` | `0.4` | Detection confidence threshold |
| `--line-ratio` | `0.6` | Counting line position as ratio of frame height |
| `--direction` | `down` | Counting direction: `up`, `down`, or `both` |
| `--output` | `None` | Save output video to file |
| `--no-display` | `False` | Run without display window |

## Project Structure

```
├── main.py            # Application entry point and CLI
├── detector.py        # YOLOv10 detection + centroid-based tracker
├── counter.py         # Line-crossing vehicle counter
├── dashboard.py       # Live dashboard overlay rendering
└── requirements.txt   # Python dependencies
```

## Controls

- Press **q** to quit the application
- Press **Ctrl+C** for graceful shutdown (prints final counts)
