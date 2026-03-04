"""
tracker.py – Lightweight IoU-based multi-person tracker.

Each unique person is assigned an integer track_id that persists across frames.
When a detection cannot be matched to an existing track for
MAX_DISAPPEARED consecutive frames the track is deregistered.

No external tracking library needed — pure Python + NumPy.
"""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from config import TRACKER_MAX_DISAPPEARED, TRACKER_IOU_THRESHOLD


@dataclass
class Track:
    track_id: int
    bbox: Tuple[int, int, int, int]      # (x1, y1, x2, y2) – latest frame
    disappeared: int = 0
    is_inspector: bool = False
    # short history of centroids for drawing the trail
    centroid_history: deque = field(default_factory=lambda: deque(maxlen=60))

    @property
    def centroid(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)


def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """Intersection-over-Union of two bounding boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union_area = area_a + area_b - inter_area

    return inter_area / union_area if union_area > 0 else 0.0


class CentroidTracker:
    """
    Associates detections to existing tracks using IoU matching.
    Uses a greedy highest-IoU-first assignment (no Hungarian algorithm
    needed at the scale of a shopfloor camera).
    """

    def __init__(self) -> None:
        self._next_id: int = 1
        self.tracks: Dict[int, Track] = {}
        self._max_disappeared = TRACKER_MAX_DISAPPEARED
        self._iou_threshold = TRACKER_IOU_THRESHOLD

    # ------------------------------------------------------------------
    def update(
        self,
        detections: List[Tuple[int, int, int, int, float]],
    ) -> Dict[int, Track]:
        """
        Parameters
        ----------
        detections : list of (x1, y1, x2, y2, conf)

        Returns
        -------
        dict  track_id → Track  (only *active* tracks)
        """
        det_bboxes = [(d[0], d[1], d[2], d[3]) for d in detections]

        # ---- Mark all tracks as "possibly disappeared" ----
        for track in self.tracks.values():
            track.disappeared += 1

        if not det_bboxes:
            # drop tracks that have been missing too long
            self._cull_tracks()
            return {tid: t for tid, t in self.tracks.items() if t.disappeared == 0}

        if not self.tracks:
            # First frame with people — register all as new tracks
            for bbox in det_bboxes:
                self._register(bbox)
            return dict(self.tracks)

        # ---- Build IoU matrix ----
        track_ids  = list(self.tracks.keys())
        track_bboxes = [self.tracks[tid].bbox for tid in track_ids]

        iou_matrix = np.zeros((len(track_ids), len(det_bboxes)), dtype=np.float32)
        for i, tb in enumerate(track_bboxes):
            for j, db in enumerate(det_bboxes):
                iou_matrix[i, j] = _iou(tb, db)

        # ---- Greedy assignment ----
        matched_tracks: set[int] = set()
        matched_dets:   set[int] = set()

        # iterate in descending IoU order
        flat_order = np.argsort(-iou_matrix.ravel())
        for flat_idx in flat_order:
            t_idx, d_idx = divmod(int(flat_idx), len(det_bboxes))
            if iou_matrix[t_idx, d_idx] < self._iou_threshold:
                break
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            tid = track_ids[t_idx]
            self.tracks[tid].bbox = det_bboxes[d_idx]
            self.tracks[tid].disappeared = 0
            self.tracks[tid].centroid_history.append(self.tracks[tid].centroid)
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)

        # ---- Register unmatched detections as new tracks ----
        for d_idx, bbox in enumerate(det_bboxes):
            if d_idx not in matched_dets:
                self._register(bbox)

        self._cull_tracks()
        return dict(self.tracks)

    # ------------------------------------------------------------------
    def set_inspector(self, track_id: int) -> bool:
        """Designate a tracked person as the patrol inspector."""
        if track_id in self.tracks:
            # Clear previous inspector flag
            for t in self.tracks.values():
                t.is_inspector = False
            self.tracks[track_id].is_inspector = True
            return True
        return False

    def get_inspector(self) -> Optional[Track]:
        for t in self.tracks.values():
            if t.is_inspector:
                return t
        return None

    # ------------------------------------------------------------------
    def _register(self, bbox: Tuple[int, int, int, int]) -> None:
        new_track = Track(track_id=self._next_id, bbox=bbox)
        new_track.centroid_history.append(new_track.centroid)
        self.tracks[self._next_id] = new_track
        self._next_id += 1

    def _cull_tracks(self) -> None:
        to_remove = [
            tid for tid, t in self.tracks.items()
            if t.disappeared > self._max_disappeared
        ]
        for tid in to_remove:
            del self.tracks[tid]
