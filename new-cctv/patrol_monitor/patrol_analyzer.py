"""
patrol_analyzer.py – Core patrol-compliance engine.

Tracks which stations a designated inspector has visited, at what times,
and how long they dwelled.  Fires alert events when:

  1. A station has not been revisited within MAX_STATION_GAP_SECONDS.
  2. The inspector visited stations out of the expected order
     (EXPECTED_PATROL_ROUTE).
  3. The inspector has been idle (not inside any station) for too long.
  4. The inspector dwell time at a station was too short to count as
     a real inspection (< MIN_DWELL_SECONDS).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple

from config import (
    EXPECTED_PATROL_ROUTE,
    MAX_STATION_GAP_SECONDS,
    MIN_DWELL_SECONDS,
    INSPECTOR_IDLE_THRESHOLD_SECONDS,
    STATIONS,
)


# ---------------------------------------------------------------------------
class AlertKind(Enum):
    STATION_NOT_VISITED   = auto()   # station gap exceeded
    WRONG_ORDER           = auto()   # visited out-of-sequence
    DWELL_TOO_SHORT       = auto()   # entered & exited too quickly
    INSPECTOR_IDLE        = auto()   # no station visited for a long time
    ROUTE_CYCLE_COMPLETE  = auto()   # good — completed one full round
    INSPECTOR_ASSIGNED    = auto()   # informational


@dataclass
class PatrolAlert:
    kind: AlertKind
    message: str
    timestamp: float = field(default_factory=time.time)
    station_id: Optional[int] = None


@dataclass
class VisitRecord:
    station_id: int
    station_name: str
    enter_time: float
    exit_time: Optional[float] = None       # None while still inside
    dwell_seconds: float = 0.0
    counted: bool = False                   # True once dwell ≥ MIN_DWELL_SECONDS


class PatrolAnalyzer:
    """
    Call `update(current_station_id_or_None)` once per frame.
    New `PatrolAlert` objects accumulate in `self.pending_alerts`.
    """

    def __init__(self) -> None:
        # --- state ---
        self.is_active: bool = False            # becomes True when inspector assigned

        self.visit_log: List[VisitRecord]  = []
        self.current_visit: Optional[VisitRecord] = None

        # station_id → time of last *counted* visit
        self.last_visit_time: Dict[int, float] = {}

        # For route-order checking
        self._route: List[int]  = list(EXPECTED_PATROL_ROUTE or [])
        self._route_pointer: int = 0            # index in _route for next expected station
        self._cycle_count: int = 0

        # Idle tracking
        self._last_station_enter_time: float = time.time()

        self.pending_alerts: List[PatrolAlert] = []
        self._all_station_ids = {s.id for s in STATIONS}
        self._min_dwell: float = MIN_DWELL_SECONDS   # exposed for summary report

    # ------------------------------------------------------------------
    def activate(self) -> None:
        """Call when an inspector is designated."""
        self.is_active = True
        self._last_station_enter_time = time.time()
        self.last_visit_time = {sid: time.time() for sid in self._all_station_ids}
        self.pending_alerts.append(PatrolAlert(
            kind=AlertKind.INSPECTOR_ASSIGNED,
            message="Patrol inspector assigned.  Monitoring started.",
        ))

    # ------------------------------------------------------------------
    def update(self, current_station_id: Optional[int]) -> None:
        """
        Called every processed frame with the station the inspector is
        currently inside (or None if they are between stations / not visible).
        """
        if not self.is_active:
            return

        now = time.time()

        # --- Entry into a new station ---
        if current_station_id is not None:
            if self.current_visit is None or self.current_visit.station_id != current_station_id:
                # Close out the previous visit if any
                self._close_current_visit(now)
                # Open a new visit
                station_name = self._name_for(current_station_id)
                self.current_visit = VisitRecord(
                    station_id=current_station_id,
                    station_name=station_name,
                    enter_time=now,
                )
                self._last_station_enter_time = now
        else:
            # Inspector is not in any station right now
            if self.current_visit is not None:
                self._close_current_visit(now)
                self.current_visit = None

            # Idle check
            idle_secs = now - self._last_station_enter_time
            if idle_secs >= INSPECTOR_IDLE_THRESHOLD_SECONDS:
                # Only fire once per idle period
                last_idle_alert_time = self._last_alert_time(AlertKind.INSPECTOR_IDLE)
                if (last_idle_alert_time is None or
                        now - last_idle_alert_time >= INSPECTOR_IDLE_THRESHOLD_SECONDS):
                    self.pending_alerts.append(PatrolAlert(
                        kind=AlertKind.INSPECTOR_IDLE,
                        message=(
                            f"Inspector has not been at any station for "
                            f"{idle_secs:.0f}s (threshold: {INSPECTOR_IDLE_THRESHOLD_SECONDS}s)."
                        ),
                    ))

        # --- Accumulate dwell & mark counted ---
        if self.current_visit is not None:
            dwell = now - self.current_visit.enter_time
            self.current_visit.dwell_seconds = dwell
            if not self.current_visit.counted and dwell >= MIN_DWELL_SECONDS:
                self._on_visit_counted(self.current_visit, now)

        # --- Periodic gap check for ALL stations ---
        self._check_station_gaps(now)

    # ------------------------------------------------------------------
    def _close_current_visit(self, now: float) -> None:
        if self.current_visit is None:
            return
        self.current_visit.exit_time = now
        self.current_visit.dwell_seconds = now - self.current_visit.enter_time
        if not self.current_visit.counted:
            if self.current_visit.dwell_seconds >= MIN_DWELL_SECONDS:
                self._on_visit_counted(self.current_visit, now)
            else:
                self.pending_alerts.append(PatrolAlert(
                    kind=AlertKind.DWELL_TOO_SHORT,
                    station_id=self.current_visit.station_id,
                    message=(
                        f"Inspector left {self.current_visit.station_name} after only "
                        f"{self.current_visit.dwell_seconds:.1f}s "
                        f"(minimum required: {MIN_DWELL_SECONDS}s). "
                        "Visit NOT counted."
                    ),
                ))
        self.visit_log.append(self.current_visit)

    def _on_visit_counted(self, visit: VisitRecord, now: float) -> None:
        """Record a valid visit and run route-order check."""
        visit.counted = True
        self.last_visit_time[visit.station_id] = now

        # Route-order check
        if self._route:
            expected_id = self._route[self._route_pointer]
            if visit.station_id == expected_id:
                self._route_pointer += 1
                if self._route_pointer >= len(self._route):
                    self._route_pointer = 0
                    self._cycle_count += 1
                    self.pending_alerts.append(PatrolAlert(
                        kind=AlertKind.ROUTE_CYCLE_COMPLETE,
                        message=(
                            f"Inspector completed patrol cycle #{self._cycle_count} "
                            f"({' → '.join(self._route_name(i) for i in self._route)})."
                        ),
                    ))
            else:
                expected_name = self._route_name(expected_id)
                self.pending_alerts.append(PatrolAlert(
                    kind=AlertKind.WRONG_ORDER,
                    station_id=visit.station_id,
                    message=(
                        f"Out-of-order visit: expected {expected_name} "
                        f"but inspector went to {visit.station_name}."
                    ),
                ))
                # Advance pointer to next occurrence of this station in route
                # so we don't get stuck
                for offset in range(1, len(self._route)):
                    idx = (self._route_pointer + offset) % len(self._route)
                    if self._route[idx] == visit.station_id:
                        self._route_pointer = (idx + 1) % len(self._route)
                        break

    def _check_station_gaps(self, now: float) -> None:
        """Fire an alert if any station hasn't been visited within the gap window."""
        for sid in self._all_station_ids:
            last_t = self.last_visit_time.get(sid)
            if last_t is None:
                continue
            gap = now - last_t
            if gap >= MAX_STATION_GAP_SECONDS:
                # Rate-limit: don't spam (fire at most once per gap period)
                last_a = self._last_alert_time(AlertKind.STATION_NOT_VISITED, sid)
                if last_a is None or now - last_a >= MAX_STATION_GAP_SECONDS:
                    self.pending_alerts.append(PatrolAlert(
                        kind=AlertKind.STATION_NOT_VISITED,
                        station_id=sid,
                        message=(
                            f"{self._name_for(sid)} has NOT been inspected for "
                            f"{gap:.0f}s (threshold: {MAX_STATION_GAP_SECONDS}s)!"
                        ),
                    ))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def pop_alerts(self) -> List[PatrolAlert]:
        """Drain and return accumulated alerts."""
        alerts, self.pending_alerts = self.pending_alerts, []
        return alerts

    def _last_alert_time(
        self, kind: AlertKind, station_id: Optional[int] = None
    ) -> Optional[float]:
        for alert in reversed(self.pending_alerts):
            if alert.kind == kind and alert.station_id == station_id:
                return alert.timestamp
        return None

    def _name_for(self, station_id: int) -> str:
        for s in STATIONS:
            if s.id == station_id:
                return s.name
        return f"Station {station_id}"

    def _route_name(self, station_id: int) -> str:
        return self._name_for(station_id).split("–")[0].strip()

    # ------------------------------------------------------------------
    # Public statistics (used by the UI)
    # ------------------------------------------------------------------
    @property
    def route_pointer(self) -> int:
        return self._route_pointer

    @property
    def cycle_count(self) -> int:
        return self._cycle_count

    def station_status(self) -> List[Dict]:
        """
        Returns a list of dicts with per-station summary for the dashboard.
        """
        now = time.time()
        result = []
        for s in STATIONS:
            last_t = self.last_visit_time.get(s.id)
            gap = now - last_t if last_t is not None else None
            result.append({
                "id":        s.id,
                "name":      s.name,
                "last_visit": last_t,
                "gap_sec":   gap,
                "overdue":   gap is not None and gap >= MAX_STATION_GAP_SECONDS,
            })
        return result

    # ------------------------------------------------------------------
    def generate_summary(self) -> Dict:
        """
        Build a structured session summary suitable for printing/logging.
        Called once when the program terminates.
        """
        now = time.time()

        # Close any open visit
        all_visits = list(self.visit_log)
        if self.current_visit is not None:
            cv = self.current_visit
            cv.exit_time = now
            cv.dwell_seconds = now - cv.enter_time
            all_visits.append(cv)

        session_start = all_visits[0].enter_time if all_visits else now
        session_duration = now - session_start

        # Per-station aggregates
        station_stats: Dict[int, Dict] = {
            s.id: {
                "name":        s.name,
                "visits":      0,
                "counted":     0,
                "total_dwell": 0.0,
                "dwells":      [],
            }
            for s in STATIONS
        }
        for v in all_visits:
            st = station_stats.get(v.station_id)
            if st is None:
                continue
            st["visits"] += 1
            if v.counted:
                st["counted"] += 1
                st["total_dwell"] += v.dwell_seconds
                st["dwells"].append(v.dwell_seconds)

        # Alert counts
        from collections import Counter
        alert_counts: Counter = Counter()
        for v in all_visits:   # alerts are logged separately; count from visit flags
            pass
        # Re-derive from visit log for short-dwell count
        short_dwells = sum(1 for v in all_visits if not v.counted and v.dwell_seconds > 0)

        # Stations never counted
        never_visited = [
            station_stats[sid]["name"]
            for sid in station_stats
            if station_stats[sid]["counted"] == 0
        ]

        return {
            "session_duration_sec": session_duration,
            "total_visits":         len(all_visits),
            "counted_visits":       sum(s["counted"] for s in station_stats.values()),
            "short_dwell_visits":   short_dwells,
            "patrol_cycles":        self._cycle_count,
            "never_visited":        never_visited,
            "station_stats":        station_stats,
            "visit_log":            all_visits,
        }
