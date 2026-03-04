"""
overlay.py – Multi-camera tiled grid UI.

Layout
------
┌──────────┬──────────┬──────────┐
│  Cam 1   │  Cam 2   │  Cam 3   │
│ Station A│ Station B│ Station C│
├──────────┼──────────┼──────────┤
│  Cam 4   │  Cam 5   │  (empty) │
│ Station D│ Station E│          │
├──────────┴──────────┴──────────┤
│         Dashboard panel        │
└────────────────────────────────┘

Inspector bounding boxes are drawn in cyan.
Worker bounding boxes are drawn in grey.
Overdue station tiles are tinted red.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

from config import (
    CALIBRATION_SECONDS,
    COLOR_ALERT_RED,
    COLOR_INSPECTOR,
    COLOR_OK_GREEN,
    COLOR_ROUTE_LINE,
    COLOR_WORKER,
    DASHBOARD_HEIGHT,
    EXPECTED_PATROL_ROUTE,
    FONT_SCALE,
    GRID_COLS,
    LINE_THICKNESS,
    MAX_STATION_GAP_SECONDS,
    TILE_HEIGHT,
    TILE_WIDTH,
    WINDOW_TITLE,
)
from patrol_monitor.alert_manager import AlertManager
from patrol_monitor.patrol_analyzer import PatrolAnalyzer
from patrol_monitor.stream_manager import CameraState


class FrameOverlay:
    """Composes all camera tiles + dashboard into one composite window."""

    def __init__(
        self,
        analyzer: PatrolAnalyzer,
        alert_manager: AlertManager,
        ordered_station_ids: List[int],
    ) -> None:
        self.analyzer = analyzer
        self.alert_mgr = alert_manager
        self._ordered_ids = ordered_station_ids        # display order of camera tiles

        self._font = cv2.FONT_HERSHEY_SIMPLEX
        self._fs   = FONT_SCALE
        self._lw   = LINE_THICKNESS

        n = len(ordered_station_ids)
        self._grid_cols = min(GRID_COLS, n)
        self._grid_rows = math.ceil(n / self._grid_cols)
        self._total_w   = self._grid_cols * TILE_WIDTH
        self._total_h   = self._grid_rows * TILE_HEIGHT + DASHBOARD_HEIGHT

        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_TITLE, self._total_w, self._total_h)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def render(
        self,
        camera_states: Dict[int, CameraState],
        frames: Dict[int, Optional[np.ndarray]],
        frame_idx: int,
        fps: float,
    ) -> np.ndarray:
        """Build and return the complete composite display frame."""
        # --- Build video grid ---
        grid_rows_imgs: List[np.ndarray] = []
        station_status = self.analyzer.station_status()

        for row in range(self._grid_rows):
            row_tiles: List[np.ndarray] = []
            for col in range(self._grid_cols):
                idx = row * self._grid_cols + col
                if idx < len(self._ordered_ids):
                    sid   = self._ordered_ids[idx]
                    state = camera_states[sid]
                    frame = frames.get(sid)
                    overdue = any(s["id"] == sid and s["overdue"] for s in station_status)
                    tile = self._build_tile(state, frame, overdue)
                else:
                    tile = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
                row_tiles.append(tile)
            grid_rows_imgs.append(np.hstack(row_tiles))

        video_area = np.vstack(grid_rows_imgs)

        # --- Dashboard ---
        dashboard = self._build_dashboard(self._total_w, station_status)

        composite = np.vstack([video_area, dashboard])

        # HUD (top-left of video area)
        self._draw_hud(composite, frame_idx, fps)

        return composite

    def show(self, composite: np.ndarray) -> None:
        cv2.imshow(WINDOW_TITLE, composite)

    # ------------------------------------------------------------------
    # Tile builder
    # ------------------------------------------------------------------
    def _build_tile(
        self,
        state: CameraState,
        frame: Optional[np.ndarray],
        overdue: bool,
    ) -> np.ndarray:
        if frame is None:
            tile = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
            cv2.putText(tile, "NO SIGNAL", (TILE_WIDTH // 4, TILE_HEIGHT // 2),
                        self._font, 0.8, (60, 60, 200), 2)
        else:
            tile = cv2.resize(frame, (TILE_WIDTH, TILE_HEIGHT))

        orig_h, orig_w = (frame.shape[:2] if frame is not None else (TILE_HEIGHT, TILE_WIDTH))
        sx = TILE_WIDTH  / orig_w
        sy = TILE_HEIGHT / orig_h

        # ---- Draw bounding boxes ----
        for tid, track in state.tracker.tracks.items():
            if track.disappeared > 0:
                continue
            is_insp = (tid == state.inspector_track_id)
            is_worker = (tid in state.worker_track_ids)
            x1, y1, x2, y2 = track.bbox
            tx1 = int(x1 * sx); ty1 = int(y1 * sy)
            tx2 = int(x2 * sx); ty2 = int(y2 * sy)
            color = COLOR_INSPECTOR if is_insp else COLOR_WORKER
            thick = self._lw + 1 if is_insp else self._lw
            cv2.rectangle(tile, (tx1, ty1), (tx2, ty2), color, thick)
            label = "INSPECTOR" if is_insp else ("W" if is_worker else "?")
            (tw, th), _ = cv2.getTextSize(label, self._font, self._fs * 0.75, 1)
            cv2.rectangle(tile, (tx1, ty1 - th - 4), (tx1 + tw + 4, ty1), color, -1)
            cv2.putText(tile, label, (tx1 + 2, ty1 - 2),
                        self._font, self._fs * 0.75, (0, 0, 0), 1)

        # ---- Inspector trail ----
        if state.inspector_track_id is not None:
            insp = state.tracker.tracks.get(state.inspector_track_id)
            if insp:
                pts = list(insp.centroid_history)
                for i in range(1, len(pts)):
                    p1 = (int(pts[i - 1][0] * sx), int(pts[i - 1][1] * sy))
                    p2 = (int(pts[i][0]     * sx), int(pts[i][1]     * sy))
                    alpha = i / len(pts)
                    cv2.line(tile, p1, p2,
                             (0, int(255 * alpha), int(255 * (1 - alpha))), 2)

        # ---- Red tint if overdue ----
        if overdue:
            overlay = tile.copy()
            cv2.rectangle(overlay, (0, 0), (TILE_WIDTH, TILE_HEIGHT), (0, 0, 180), -1)
            cv2.addWeighted(overlay, 0.18, tile, 0.82, 0, tile)

        # ---- Tile header bar ----
        bar_h = 28
        status_color = state.color
        cv2.rectangle(tile, (0, 0), (TILE_WIDTH, bar_h), (20, 20, 20), -1)
        cv2.rectangle(tile, (0, 0), (TILE_WIDTH, bar_h), status_color, 2)

        short_name = state.station_name.split("–")[-1].strip()[:24]
        cv2.putText(tile, f"S{state.station_id} {short_name}", (6, 19),
                    self._font, self._fs * 0.75, status_color, 1)

        # ---- Presence badge ----
        badge_txt   = "INSPECTOR PRESENT" if state.inspector_present else ""
        badge_color = COLOR_INSPECTOR if state.inspector_present else (0, 0, 0)
        if badge_txt:
            (bw, bh), _ = cv2.getTextSize(badge_txt, self._font, self._fs * 0.65, 1)
            bx = TILE_WIDTH - bw - 8
            cv2.rectangle(tile, (bx - 2, 4), (TILE_WIDTH - 4, bar_h - 4), badge_color, -1)
            cv2.putText(tile, badge_txt, (bx, 19),
                        self._font, self._fs * 0.65, (0, 0, 0), 1)

        # ---- Calibrating overlay ----
        if not state.calibrated:
            elapsed = time.time() - state.start_time
            remain  = max(0, CALIBRATION_SECONDS - elapsed)
            txt = f"CALIBRATING {remain:.1f}s"
            (tw, th), _ = cv2.getTextSize(txt, self._font, self._fs, 1)
            cx = (TILE_WIDTH - tw) // 2
            cy = (TILE_HEIGHT + th) // 2
            cv2.rectangle(tile, (cx - 6, cy - th - 6), (cx + tw + 6, cy + 6),
                          (0, 0, 0), -1)
            cv2.putText(tile, txt, (cx, cy), self._font, self._fs, (0, 200, 255), 1)

        # ---- Overdue banner ----
        if overdue:
            cv2.putText(tile, "!! OVERDUE !!", (6, TILE_HEIGHT - 10),
                        self._font, self._fs * 0.85, (0, 0, 255), 2)

        return tile

    # ------------------------------------------------------------------
    # Dashboard
    # ------------------------------------------------------------------
    def _build_dashboard(self, width: int, station_status: list) -> np.ndarray:
        panel = np.zeros((DASHBOARD_HEIGHT, width, 3), dtype=np.uint8)
        panel[:] = (28, 28, 28)
        cv2.line(panel, (0, 0), (width, 0), (80, 80, 80), 1)

        half = width // 2
        self._draw_station_grid(panel, half, station_status)
        self._draw_alert_feed(panel, half, width)
        return panel

    def _draw_station_grid(self, panel: np.ndarray, max_x: int, status: list) -> None:
        cv2.putText(panel, "STATION STATUS", (8, 18),
                    self._font, self._fs * 0.85, (180, 180, 180), 1)

        col_w = max(1, max_x // max(1, len(status)))
        for i, s in enumerate(status):
            x  = 8 + i * col_w
            gap = s["gap_sec"]
            if gap is None:
                color = (100, 100, 100); label = "---"
            elif s["overdue"]:
                color = COLOR_ALERT_RED; label = f"{gap:.0f}s"
            else:
                frac = min(1.0, gap / MAX_STATION_GAP_SECONDS)
                g = int(200 * (1 - frac)); r = int(200 * frac)
                color = (0, g, r); label = f"{gap:.0f}s"

            bx1, by1 = x, 28
            bx2, by2 = x + col_w - 6, 108
            ov = panel.copy()
            cv2.rectangle(ov, (bx1, by1), (bx2, by2), color, -1)
            cv2.addWeighted(ov, 0.15, panel, 0.85, 0, panel)
            cv2.rectangle(panel, (bx1, by1), (bx2, by2), color, 2)

            short = s["name"].split("–")[0].strip()
            cv2.putText(panel, short,   (bx1 + 4, by1 + 18), self._font, self._fs * 0.65, color, 1)
            cv2.putText(panel, label,   (bx1 + 4, by1 + 40), self._font, self._fs * 0.9,  color, 1)
            ok_str = "OVERDUE!" if s["overdue"] else "OK"
            ok_col = COLOR_ALERT_RED if s["overdue"] else COLOR_OK_GREEN
            cv2.putText(panel, ok_str,  (bx1 + 4, by1 + 62), self._font, self._fs * 0.65, ok_col, 1)

        # Route progress bar
        if EXPECTED_PATROL_ROUTE and self.analyzer.is_active:
            ptr = self.analyzer.route_pointer % len(EXPECTED_PATROL_ROUTE)
            route_str = "Route: " + " → ".join(
                f"[S{sid}]" if i == ptr else f"S{sid}"
                for i, sid in enumerate(EXPECTED_PATROL_ROUTE)
            )
            cycles = f"  Cycles: {self.analyzer.cycle_count}"
            cv2.putText(panel, route_str + cycles,
                        (8, DASHBOARD_HEIGHT - 14),
                        self._font, self._fs * 0.7, COLOR_ROUTE_LINE, 1)

    def _draw_alert_feed(self, panel: np.ndarray, x_start: int, x_end: int) -> None:
        cv2.line(panel, (x_start, 0), (x_start, DASHBOARD_HEIGHT), (80, 80, 80), 1)
        cv2.putText(panel, "ALERT FEED", (x_start + 8, 18),
                    self._font, self._fs * 0.85, (180, 180, 180), 1)

        active = self.alert_mgr.active_display_alerts()
        y = 38
        char_budget = (x_end - x_start - 20) // 7
        for alert, color in reversed(active[-5:]):
            msg = alert.message
            if len(msg) > char_budget:
                msg = msg[:char_budget - 1] + "…"
            cv2.putText(panel, msg, (x_start + 8, y),
                        self._font, self._fs * 0.65, color, 1)
            y += 20
            if y > DASHBOARD_HEIGHT - 10:
                break

    def _draw_hud(self, frame: np.ndarray, frame_idx: int, fps: float) -> None:
        lines = [f"FPS: {fps:.1f}   Frame: {frame_idx}"]
        if not self.analyzer.is_active:
            lines.append("Monitoring will start after calibration…")
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (8, 22 + i * 20),
                        self._font, self._fs * 0.8, (220, 220, 220), 1)

    # ------------------------------------------------------------------
    # Click → (station_id, tile_local_x, tile_local_y, orig_w, orig_h)
    # ------------------------------------------------------------------
    def click_to_tile(self, cx: int, cy: int) -> Optional[int]:
        """
        Map a composite-frame click to a station_id.
        Returns None if the click lands in the dashboard or an empty cell.
        """
        video_h = self._grid_rows * TILE_HEIGHT
        if cy >= video_h:
            return None
        col = cx // TILE_WIDTH
        row = cy // TILE_HEIGHT
        idx = row * self._grid_cols + col
        if idx < len(self._ordered_ids):
            return self._ordered_ids[idx]
        return None

    def tile_local_coords(self, cx: int, cy: int) -> tuple[int, int]:
        """Return (x, y) relative to the top-left of the tile the click fell in."""
        return cx % TILE_WIDTH, cy % TILE_HEIGHT
