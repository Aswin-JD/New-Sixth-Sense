"""
config.py – Central configuration for the Patrol Inspector Monitoring System.

Each station is monitored by its OWN dedicated camera.
video_source accepts:
  • Absolute or relative path to a video file  (e.g. "videos/station_a.mp4")
  • Integer camera index as a string           (e.g. "0", "1", "2" …)
"""

from dataclasses import dataclass
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Station definitions  –  one entry per camera
# ---------------------------------------------------------------------------
@dataclass
class StationConfig:
    id: int
    name: str
    video_source: str                           # video file path OR "0","1",… webcam
    color: Tuple[int, int, int] = (0, 255, 0)  # BGR tile border / label colour


STATIONS: List[StationConfig] = [
    StationConfig(id=1, name="Zone 1", video_source="videos/zone1.mp4", color=(0, 255, 0)),
    StationConfig(id=2, name="Zone 2", video_source="videos/zone2.mp4", color=(0, 200, 255)),
    StationConfig(id=3, name="Zone 3", video_source="videos/zone3.mp4", color=(255, 128, 0)),
    StationConfig(id=4, name="Zone 4", video_source="videos/zone4.mp4", color=(128, 0, 255)),
    StationConfig(id=5, name="Zone 5", video_source="videos/zone5.mp4", color=(0, 128, 255)),
]

# ---------------------------------------------------------------------------
# Expected patrol route
# Inspectors must visit stations in this order (cyclic).
# Set to [] to disable order checking (only gap/dwell is enforced).
# ---------------------------------------------------------------------------
EXPECTED_PATROL_ROUTE: List[int] = [1, 2, 3, 4, 5]   # station IDs in order

# ---------------------------------------------------------------------------
# Calibration window
# On startup the system watches each camera for this many seconds.
# Any person visible DURING this window = permanent worker (ignored thereafter).
# Any person who ENTERS AFTER the window ends = patrol inspector.
# ---------------------------------------------------------------------------
CALIBRATION_SECONDS: float = 5.0

# ---------------------------------------------------------------------------
# Timing thresholds
# ---------------------------------------------------------------------------
MAX_STATION_GAP_SECONDS: int  = 30           # Lowered to 30s for faster testing alerts (default 120)
MIN_DWELL_SECONDS: float      = 3.0          # walk-throughs shorter than this don't count
INSPECTOR_IDLE_THRESHOLD_SECONDS: int = 40   # alert if inspector unseen for this long

# ---------------------------------------------------------------------------
# Tracker settings
# ---------------------------------------------------------------------------
TRACKER_MAX_DISAPPEARED: int  = 30           # frames before a track is dropped
TRACKER_IOU_THRESHOLD: float  = 0.30         # minimum IoU for association

# ---------------------------------------------------------------------------
# Detection settings
# ---------------------------------------------------------------------------
YOLO_MODEL: str               = "yolov8n.pt" # swap for yolov8s/m for better accuracy
DETECTION_CONFIDENCE: float   = 0.45
DETECTION_CLASSES: List[int]  = [0]          # COCO class 0 = person

# ---------------------------------------------------------------------------
# Display / UI settings
# ---------------------------------------------------------------------------
WINDOW_TITLE: str     = "Patrol Inspector Monitor"
TILE_WIDTH: int       = 480       # pixel width of each camera tile in the grid
TILE_HEIGHT: int      = 300       # pixel height of each camera tile
GRID_COLS: int        = 3         # max columns in the camera grid
DASHBOARD_HEIGHT: int = 220       # height of the bottom dashboard panel
FONT_SCALE: float     = 0.50
LINE_THICKNESS: int   = 2

# Colour scheme (BGR)
COLOR_INSPECTOR     = (0,   255, 255)   # cyan  – inspector bounding box
COLOR_WORKER        = (200, 200, 200)   # grey  – permanent worker bounding box
COLOR_ALERT_RED     = (0,   0,   220)
COLOR_ALERT_ORANGE  = (0,  165, 255)
COLOR_OK_GREEN      = (0,  200,  80)
COLOR_ROUTE_LINE    = (255, 255,   0)

# ---------------------------------------------------------------------------
# Gemini API (used to generate plain-English session summary on exit)
# ---------------------------------------------------------------------------
GEMINI_API_KEY: str = "AIzaSyD9E-dzmqLXJxku0UoxWLn9Y0gaKzbang8"
GEMINI_MODEL:   str = "gemini-1.5-flash"   # fast & free-tier friendly

# ---------------------------------------------------------------------------
# Alert log file
# ---------------------------------------------------------------------------
ALERT_LOG_FILE: str = "patrol_alerts.log"
