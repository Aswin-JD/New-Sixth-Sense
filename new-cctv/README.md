# Patrol Inspector Monitoring System

Real-time CCTV analysis that verifies patrol inspectors are visiting every
workstation on time and in the correct order.

---

## Features

| Feature | Detail |
|---|---|
| Person detection | YOLOv8-nano (swappable for larger model) |
| Multi-person tracking | Custom IoU-based tracker — no extra deps |
| Station zones | 5 configurable stations (edit `config.py`) |
| Route enforcement | Alerts when inspector skips or reorders stations |
| Gap timer | Per-station countdown — alert if not visited within threshold |
| Dwell check | Walk-throughs < 3 s don't count as inspections |
| Inspector assignment | Click the person in the video window |
| Alert log | Written to `patrol_alerts.log` |

---

## Quick Start

### 1 — Install dependencies

```bash
pip install -r requirements.txt
```

> YOLOv8 weights (`yolov8n.pt`) are downloaded automatically on first run.

### 2 — Configure stations

Open **`config.py`** and edit the `STATIONS` list.  
Each station is defined by a **normalised bounding box** `(x1, y1, x2, y2)`
where 0.0 = left/top edge and 1.0 = right/bottom edge of the video frame.

```python
StationConfig(id=1, name="Station A – Lathe",
              bbox_norm=(0.02, 0.10, 0.22, 0.55), color=(0, 255, 0)),
```

Adjust `MAX_STATION_GAP_SECONDS`, `MIN_DWELL_SECONDS`, and
`EXPECTED_PATROL_ROUTE` to match your shopfloor policy.

### 3 — Run

```bash
python main.py --video /path/to/shopfloor.mp4
```

Optional flags:

| Flag | Default | Meaning |
|---|---|---|
| `--skip N` | 1 | Process every Nth frame (speeds up slow machines) |
| `--no-detect` | off | Disable YOLO; show zones only (debug) |

### 4 — Assign the inspector

When the video appears:

1. **Left-click** directly on the person you want to monitor as the inspector.
   Their box turns **cyan** and monitoring starts immediately.
2. The bottom dashboard shows per-station gap timers and a live alert feed.
3. An arrow overlaid on the inspector points to the **next expected station**.

### 5 — Keyboard shortcuts

| Key | Action |
|---|---|
| `P` | Pause / Resume |
| `R` | Reset inspector assignment |
| `Q` / `ESC` | Quit |

---

## Project Structure

```
new-cctv/
├── main.py                   ← Entry point
├── config.py                 ← All tuneable parameters
├── patrol_monitor/
│   ├── detector.py           ← YOLOv8 wrapper
│   ├── tracker.py            ← IoU-based multi-person tracker
│   ├── zone_manager.py       ← Station zone hit-testing
│   ├── patrol_analyzer.py    ← Route / gap / dwell logic
│   └── alert_manager.py      ← Alert display & log
├── ui/
│   └── overlay.py            ← OpenCV rendering (zones, trails, dashboard)
├── requirements.txt
└── patrol_alerts.log         ← Created on first run
```

---

## Alert Types

| Alert | Trigger |
|---|---|
| `STATION_NOT_VISITED` | Station gap exceeds `MAX_STATION_GAP_SECONDS` |
| `WRONG_ORDER` | Inspector visited a station out of `EXPECTED_PATROL_ROUTE` sequence |
| `DWELL_TOO_SHORT` | Inspector left a station in less than `MIN_DWELL_SECONDS` |
| `INSPECTOR_IDLE` | Inspector has not entered any station for `INSPECTOR_IDLE_THRESHOLD_SECONDS` |
| `ROUTE_CYCLE_COMPLETE` | Inspector completed one full patrol round (positive) |

---

## Tips

- **Camera angle**: a top-down or 45° angle gives the best foot-point detection.
- **Multiple inspectors**: click a different person at any time to re-assign.
- **Larger model**: change `YOLO_MODEL = "yolov8s.pt"` in `config.py` for better
  detection at the cost of speed.
- **GPU**: change `device="cpu"` → `device=0` in `detector.py` to use CUDA.
