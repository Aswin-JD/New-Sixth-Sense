"""
session_writer.py – Continuously persists session state to session_data.json
in a background thread every SESSION_WRITE_INTERVAL seconds.

Because it writes independently of the main loop, session data survives
SIGABRT / SIGKILL / hard crashes that kill Python before any exit handler runs.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from typing import TYPE_CHECKING

SESSION_FILE = "session_data.json"
SESSION_WRITE_INTERVAL = 3.0   # seconds between writes


class SessionWriter:
    def __init__(self, analyzer) -> None:
        self._analyzer = analyzer
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="session-writer"
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        # Do one final write before stopping
        self._write()

    def _loop(self) -> None:
        while not self._stop_event.wait(SESSION_WRITE_INTERVAL):
            self._write()

    def _write(self) -> None:
        try:
            data = self._build_data()
            tmp = SESSION_FILE + ".tmp"
            with open(tmp, "w") as f:
                json.dump(data, f, indent=2)
            import os
            os.replace(tmp, SESSION_FILE)   # atomic rename
        except Exception as exc:
            pass   # never crash the main process

    def _build_data(self) -> dict:
        a = self._analyzer
        now = time.time()

        visits = []
        # include open current visit
        all_visits = list(a.visit_log)
        if a.current_visit is not None:
            all_visits = all_visits + [a.current_visit]

        for v in all_visits:
            dwell = v.dwell_seconds if v.exit_time else (now - v.enter_time)
            visits.append({
                "station_id":   v.station_id,
                "station_name": v.station_name,
                "enter_time":   v.enter_time,
                "enter_str":    datetime.fromtimestamp(v.enter_time).strftime("%H:%M:%S"),
                "dwell_sec":    round(dwell, 2),
                "counted":      v.counted,
            })

        station_stats = {}
        for s in a._all_station_ids:
            # find matching visits
            sv = [v for v in all_visits if v.station_id == s]
            counted = [v for v in sv if v.counted]
            total_dwell = sum((v.dwell_seconds if v.exit_time else now - v.enter_time) for v in counted)
            avg_dwell = total_dwell / len(counted) if counted else 0.0
            station_stats[str(s)] = {
                "id":          s,
                "name":        a._name_for(s),
                "visits":      len(sv),
                "counted":     len(counted),
                "total_dwell": round(total_dwell, 2),
                "avg_dwell":   round(avg_dwell, 2),
            }

        session_start = visits[0]["enter_time"] if visits else now
        duration = now - session_start

        never_visited = [
            a._name_for(sid) for sid in a._all_station_ids
            if not any(v["counted"] and v["station_id"] == sid for v in visits)
        ]

        return {
            "written_at":          datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "session_start":       datetime.fromtimestamp(session_start).strftime("%Y-%m-%d %H:%M:%S"),
            "session_duration_sec": round(duration, 1),
            "is_active":           a.is_active,
            "patrol_cycles":       a._cycle_count,
            "total_visits":        len(visits),
            "counted_visits":      sum(1 for v in visits if v["counted"]),
            "short_dwell_visits":  sum(1 for v in visits if not v["counted"] and v["dwell_sec"] > 0),
            "never_visited":       never_visited,
            "station_stats":       station_stats,
            "visit_log":           visits,
        }
