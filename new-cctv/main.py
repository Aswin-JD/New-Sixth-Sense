"""
main.py – Patrol Inspector Monitoring System (multi-camera edition)
===================================================================

Each station is watched by its own camera.  The inspector is identified
as any person who ENTERS a camera after the calibration window.

Usage
-----
    python main.py

    # Override specific video sources at the command line
    python main.py --videos stationA.mp4 stationB.mp4 stationC.mp4 stationD.mp4 stationE.mp4

    # Run every 2nd frame per camera (faster on slow machines)
    python main.py --skip 2

    # Skip detection entirely (for layout testing)
    python main.py --no-detect

Controls
--------
    Left-click inside a camera tile  →  Override: designate that tracked
                                         person as the inspector for that camera
    R     →  Reset all inspector assignments
    P     →  Pause / Resume
    Q/ESC →  Quit
"""

from __future__ import annotations

import argparse
import atexit
import signal
import sys
import time
from typing import Dict, Optional

import cv2

import os
sys.path.insert(0, os.path.dirname(__file__))

from config import STATIONS, TILE_HEIGHT, TILE_WIDTH, WINDOW_TITLE
from patrol_monitor import (
    PersonDetector,
    PatrolAnalyzer,
    AlertManager,
    StreamManager,
)
from patrol_monitor.stream_manager import CameraState
from patrol_monitor.session_writer import SessionWriter
from ui import FrameOverlay


# ---------------------------------------------------------------------------
_click_pos: Optional[tuple] = None

def _mouse_cb(event, x, y, flags, param) -> None:
    global _click_pos
    if event == cv2.EVENT_LBUTTONDOWN:
        _click_pos = (x, y)


# ---------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Patrol Monitor – multi-camera")
    ap.add_argument(
        "--videos", nargs="*", metavar="SRC",
        help="Override video sources in station order "
             "(file paths or camera indices). Falls back to config.py values.",
    )
    ap.add_argument("--skip", type=int, default=1,
                    help="Process every Nth frame per camera (default: 1)")
    ap.add_argument("--no-detect", action="store_true",
                    help="Disable YOLO (show feeds only – for debugging)")
    return ap.parse_args()


# ---------------------------------------------------------------------------
def main() -> None:
    args = _parse_args()

    # Optionally override video sources from the command line
    if args.videos:
        if len(args.videos) != len(STATIONS):
            print(
                f"[ERROR] --videos requires exactly {len(STATIONS)} sources "
                f"(one per station). Got {len(args.videos)}."
            )
            sys.exit(1)
        for cfg, src in zip(STATIONS, args.videos):
            cfg.video_source = src

    # --- Initialise components ---
    stream_mgr = StreamManager()
    stream_mgr.open()

    analyzer  = PatrolAnalyzer()
    alert_mgr = AlertManager()

    # ---------------------------------------------------------------
    # Background session writer – writes session_data.json every few
    # seconds so data survives hard crashes (SIGABRT / SIGKILL).
    # Run  `python summarize.py`  AFTER quitting to get the AI summary.
    # ---------------------------------------------------------------
    session_writer = SessionWriter(analyzer)
    session_writer.start()
    print("[Info] Session writer started → session_data.json updated every 3 s")
    print("[Info] Run `python summarize.py` after quitting to generate the summary.\n")

    # Register summary to fire on ANY exit: atexit covers normal + sys.exit,
    # SIGTERM covers kill/shutdown, KeyboardInterrupt is caught in the loop.
    _summary_done = [False]
    def _run_summary():
        if not _summary_done[0]:
            _summary_done[0] = True
            session_writer.stop()   # final JSON flush
            alert_mgr.print_and_log_summary(analyzer)
            alert_mgr.close()

    atexit.register(_run_summary)
    signal.signal(signal.SIGTERM, lambda *_: (_run_summary(), sys.exit(0)))

    ordered_ids = [cfg.id for cfg in STATIONS]
    overlay = FrameOverlay(analyzer, alert_mgr, ordered_ids)

    # Register mouse callback after the window is created
    cv2.setMouseCallback(WINDOW_TITLE, _mouse_cb)

    detector: Optional[PersonDetector] = None
    if not args.no_detect:
        try:
            detector = PersonDetector()
        except ImportError as exc:
            print(f"[WARN] {exc}")
            print("[WARN] Running WITHOUT detection. Install ultralytics to enable.")

    # Per-camera frame counters for --skip
    cam_frame_counts: Dict[int, int] = {cfg.id: 0 for cfg in STATIONS}

    global _click_pos
    frame_idx = 0
    paused    = False
    fps_meter = _FPS()

    print("\n[Controls]  Click a person to override inspector  |  R=reset  |  P=pause  |  Q/ESC=quit")
    print("[Info]      Calibration window: first few seconds — workers are locked in automatically.\n")

    try:
        while True:
            if not paused:
                frames = stream_mgr.read_all()

                for sid, frame in frames.items():
                    if frame is None:
                        continue
                    cam_frame_counts[sid] += 1
                    if cam_frame_counts[sid] % args.skip != 0:
                        continue

                    detections = detector.detect(frame) if detector else []
                    stream_mgr.update_tracking(sid, frame, detections)

                frame_idx += 1
                fps_meter.tick()

                # --- Determine inspector's current station ---
                current_station_id: Optional[int] = None
                all_calibrated = all(
                    stream_mgr.cameras[sid].calibrated for sid in ordered_ids
                )

                if all_calibrated and not analyzer.is_active:
                    analyzer.activate()

                if analyzer.is_active:
                    for sid in ordered_ids:
                        if stream_mgr.cameras[sid].inspector_present:
                            current_station_id = sid
                            break

                    analyzer.update(current_station_id)
                    alert_mgr.ingest(analyzer.pop_alerts())

            # --- Render ---
            composite = overlay.render(
                stream_mgr.cameras,
                stream_mgr.read_all(),
                frame_idx,
                fps_meter.fps,
            )
            overlay.show(composite)

            # --- Keyboard ---
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord('p'):
                paused = not paused
                print(f"[{'PAUSED' if paused else 'RESUMED'}]")
            elif key == ord('r'):
                for state in stream_mgr.cameras.values():
                    state.inspector_track_id = None
                analyzer.is_active = False
                print("[INFO] Inspector assignments reset.")

            # --- Mouse click override ---
            if _click_pos is not None:
                cx, cy = _click_pos
                _click_pos = None
                _handle_click(cx, cy, overlay, stream_mgr, frames)

    except KeyboardInterrupt:
        print("\n[Interrupted]  Generating summary…")

    finally:
        stream_mgr.close()
        cv2.destroyAllWindows()
        _run_summary()
        print(f"[Done] {frame_idx} iterations.  Full log → patrol_alerts.log")


# ---------------------------------------------------------------------------
def _handle_click(
    cx: int, cy: int,
    overlay: FrameOverlay,
    stream_mgr: StreamManager,
    latest_frames: Dict,
) -> None:
    """
    Map a composite-frame click back to a specific track in a specific camera
    and manually designate that person as the inspector for that camera.
    """
    station_id = overlay.click_to_tile(cx, cy)
    if station_id is None:
        return

    lx, ly = overlay.tile_local_coords(cx, cy)
    state  = stream_mgr.cameras[station_id]
    frame  = latest_frames.get(station_id)

    if frame is None:
        return

    orig_h, orig_w = frame.shape[:2]
    orig_x = int(lx * orig_w / TILE_WIDTH)
    orig_y = int(ly * orig_h / TILE_HEIGHT)

    best_tid  = None
    best_area = float("inf")

    for tid, track in state.tracker.tracks.items():
        if track.disappeared > 0:
            continue
        x1, y1, x2, y2 = track.bbox
        if x1 <= orig_x <= x2 and y1 <= orig_y <= y2:
            area = (x2 - x1) * (y2 - y1)
            if area < best_area:
                best_area = area
                best_tid  = tid

    if best_tid is not None:
        # Remove from worker set so automatic logic doesn't override the choice
        state.worker_track_ids.discard(best_tid)
        state.inspector_track_id = best_tid
        print(f"[Override] Inspector manually set to Track #{best_tid} in {state.station_name}")
    else:
        print(f"[Click] No person at that position in {state.station_name}")


# ---------------------------------------------------------------------------
class _FPS:
    def __init__(self, window: int = 30) -> None:
        self._ts: list = []
        self._window = window
        self.fps: float = 0.0

    def tick(self) -> None:
        now = time.time()
        self._ts.append(now)
        if len(self._ts) > self._window:
            self._ts.pop(0)
        if len(self._ts) >= 2:
            self.fps = (len(self._ts) - 1) / (self._ts[-1] - self._ts[0])


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
