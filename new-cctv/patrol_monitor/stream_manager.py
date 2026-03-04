"""
stream_manager.py – Threaded multi-camera reader.

One background thread per camera continuously grabs the latest frame so
that the main processing loop is never blocked by I/O.

Key concepts
------------
CameraState    – all per-camera mutable state (tracker, calibration, etc.)
StreamManager  – owns all CameraState objects and the reader threads
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import CALIBRATION_SECONDS, STATIONS
from patrol_monitor.tracker import CentroidTracker, Track


# ---------------------------------------------------------------------------
@dataclass
class CameraState:
    station_id:   int
    station_name: str
    color:        tuple    # BGR colour for UI

    cap:   cv2.VideoCapture = field(repr=False, default=None)     # type: ignore
    lock:  threading.Lock   = field(default_factory=threading.Lock)

    # Latest decoded frame (BGR); None until the first frame arrives
    frame: Optional[np.ndarray] = None

    # Tracker for this camera's feed
    tracker: CentroidTracker = field(default_factory=CentroidTracker)

    # Track-IDs that were present during the calibration window = workers
    worker_track_ids: set = field(default_factory=set)

    # True once the calibration window has closed
    calibrated: bool = False

    # Track-ID of the inspector in THIS camera (None if inspector not present)
    inspector_track_id: Optional[int] = None

    # Wall-clock time when this camera opened
    start_time: float = field(default_factory=time.time)

    # Per-camera frame counter (approx)
    frame_count: int = 0

    @property
    def inspector_present(self) -> bool:
        """True when the inspector is currently visible in this camera."""
        return self.inspector_track_id is not None

    def get_inspector_track(self) -> Optional[Track]:
        if self.inspector_track_id is None:
            return None
        return self.tracker.tracks.get(self.inspector_track_id)


# ---------------------------------------------------------------------------
class StreamManager:
    """
    Opens one VideoCapture per station and reads frames in background threads.
    """

    def __init__(self) -> None:
        self.cameras: Dict[int, CameraState] = {}  # station_id → CameraState
        self._threads: List[threading.Thread] = []
        self._running = False

    # ------------------------------------------------------------------
    def open(self) -> None:
        """Open all cameras defined in STATIONS and start reader threads."""
        self._running = True
        for cfg in STATIONS:
            source: str | int = cfg.video_source
            # Allow integer strings like "0" to open webcam index 0
            if isinstance(source, str) and source.isdigit():
                source = int(source)

            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                print(f"[WARN] Cannot open source for {cfg.name}: {cfg.video_source}")
                # Create a black placeholder so the UI still renders
                cap = None   # type: ignore

            state = CameraState(
                station_id=cfg.id,
                station_name=cfg.name,
                color=cfg.color,
                cap=cap,
                start_time=time.time(),
            )
            self.cameras[cfg.id] = state
            t = threading.Thread(
                target=self._reader_loop,
                args=(state,),
                daemon=True,
                name=f"reader-station{cfg.id}",
            )
            self._threads.append(t)
            t.start()
            print(f"[Stream] Opened camera for {cfg.name}  ({cfg.video_source})")

    # ------------------------------------------------------------------
    def _reader_loop(self, state: CameraState) -> None:
        """Background thread: continuously reads frames from one camera."""
        while self._running:
            if state.cap is None:
                # Dead camera – provide a black frame
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                with state.lock:
                    state.frame = blank
                time.sleep(0.033)
                continue

            ret, frame = state.cap.read()
            if not ret:
                # End of file → loop
                state.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            with state.lock:
                state.frame = frame
                state.frame_count += 1

    # ------------------------------------------------------------------
    def read_all(self) -> Dict[int, Optional[np.ndarray]]:
        """Return the latest frame for every station_id (thread-safe copy)."""
        result: Dict[int, Optional[np.ndarray]] = {}
        for sid, state in self.cameras.items():
            with state.lock:
                result[sid] = state.frame.copy() if state.frame is not None else None
        return result

    # ------------------------------------------------------------------
    def update_tracking(
        self,
        station_id: int,
        frame: np.ndarray,
        detections: list,   # list of (x1,y1,x2,y2,conf)
    ) -> None:
        """
        Run the tracker for one camera and apply the inspector-detection
        heuristic:
          • During calibration window  → record all track-IDs as workers.
          • After calibration window   → any track-ID NOT in the worker set
                                         is treated as the patrol inspector.
        """
        state = self.cameras[station_id]
        tracks = state.tracker.update(detections)

        now = time.time()
        elapsed = now - state.start_time

        if not state.calibrated:
            if elapsed < CALIBRATION_SECONDS:
                # Record every currently-seen track as a permanent worker
                state.worker_track_ids.update(tracks.keys())
            else:
                state.calibrated = True
                print(
                    f"[Calibrated] {state.station_name}  |  "
                    f"workers locked: {sorted(state.worker_track_ids)}"
                )

        if state.calibrated:
            # Find any non-worker, non-disappeared track
            inspector_candidates = [
                tid for tid, t in tracks.items()
                if tid not in state.worker_track_ids and t.disappeared == 0
            ]
            if inspector_candidates:
                # Pick the largest bbox (most prominent person)
                best = max(
                    inspector_candidates,
                    key=lambda tid: _bbox_area(tracks[tid].bbox),
                )
                state.inspector_track_id = best
            else:
                state.inspector_track_id = None

    # ------------------------------------------------------------------
    def close(self) -> None:
        self._running = False
        for state in self.cameras.values():
            if state.cap is not None:
                state.cap.release()


# ---------------------------------------------------------------------------
def _bbox_area(bbox: Tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = bbox
    return max(0, (x2 - x1) * (y2 - y1))
