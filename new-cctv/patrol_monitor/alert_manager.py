"""
alert_manager.py – Handles display and persistence of PatrolAlerts.

  * Maintains a rolling on-screen alert queue (shown in the dashboard).
  * Writes a timestamped log to ALERT_LOG_FILE.
  * Plays a terminal beep for critical alerts.
"""

from __future__ import annotations

import sys
import time
from collections import deque
from datetime import datetime
from typing import Deque, List, Tuple

from config import ALERT_LOG_FILE, COLOR_ALERT_RED, COLOR_ALERT_ORANGE, COLOR_OK_GREEN
from patrol_monitor.patrol_analyzer import AlertKind, PatrolAlert


# Max number of alerts shown on screen at once
_MAX_DISPLAY = 6

# Seconds an alert stays visible
_ALERT_TTL = 20.0


class _TimedAlert:
    def __init__(self, alert: PatrolAlert) -> None:
        self.alert = alert
        self.expire_at = time.time() + _ALERT_TTL


class AlertManager:
    """
    Ingests PatrolAlert objects, logs them to file, and keeps a display
    buffer that the UI can read.
    """

    def __init__(self) -> None:
        self._display_queue: Deque[_TimedAlert] = deque(maxlen=_MAX_DISPLAY)
        self._log_handle = open(ALERT_LOG_FILE, "a", buffering=1)
        self._log_handle.write(
            f"\n{'='*60}\n"
            f"Session started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"{'='*60}\n"
        )

    # ------------------------------------------------------------------
    def ingest(self, alerts: List[PatrolAlert]) -> None:
        for a in alerts:
            self._log(a)
            self._display_queue.append(_TimedAlert(a))
            if a.kind in (AlertKind.STATION_NOT_VISITED, AlertKind.INSPECTOR_IDLE):
                self._beep()

    # ------------------------------------------------------------------
    def active_display_alerts(self) -> List[Tuple[PatrolAlert, Tuple[int, int, int]]]:
        """
        Returns list of (alert, bgr_color) for currently visible alerts.
        Expired entries are silently dropped.
        """
        now = time.time()
        result = []
        alive = deque()
        for ta in self._display_queue:
            if ta.expire_at > now:
                alive.append(ta)
                color = self._alert_color(ta.alert.kind)
                result.append((ta.alert, color))
        self._display_queue = alive
        return result

    # ------------------------------------------------------------------
    @staticmethod
    def _alert_color(kind: AlertKind) -> Tuple[int, int, int]:
        if kind in (AlertKind.STATION_NOT_VISITED, AlertKind.INSPECTOR_IDLE,
                    AlertKind.WRONG_ORDER):
            return COLOR_ALERT_RED
        if kind in (AlertKind.DWELL_TOO_SHORT,):
            return COLOR_ALERT_ORANGE
        return COLOR_OK_GREEN

    def _log(self, alert: PatrolAlert) -> None:
        ts = datetime.fromtimestamp(alert.timestamp).strftime("%H:%M:%S")
        self._log_handle.write(f"[{ts}] {alert.kind.name:26s} {alert.message}\n")

    @staticmethod
    def _beep() -> None:
        try:
            sys.stdout.write("\a")
            sys.stdout.flush()
        except Exception:
            pass

    # ------------------------------------------------------------------
    def print_and_log_summary(self, analyzer) -> None:
        """
        1. Build raw stats and write them to the log file immediately (flushed).
        2. Call Gemini with a 30-second timeout for the plain-English paragraph.
        3. Append the AI paragraph to the log and print everything.
        """
        import textwrap, concurrent.futures

        try:
            summary = analyzer.generate_summary()
        except Exception as exc:
            self._log_handle.write(f"[ERROR] generate_summary failed: {exc}\n")
            self._log_handle.flush()
            print(f"[ERROR] Could not build summary: {exc}")
            return

        sep = "=" * 62

        # ---- Build raw data string ----
        dur = summary["session_duration_sec"]
        h, rem = divmod(int(dur), 3600)
        m, s   = divmod(rem, 60)
        dur_str = f"{h}h {m}m {s}s" if h else f"{m}m {s}s"

        zone_lines = []
        for sid, st in summary["station_stats"].items():
            avg = (st["total_dwell"] / st["counted"]) if st["counted"] else 0.0
            zone_lines.append(
                f"  {st['name']}: {st['counted']} valid visit(s), avg dwell {avg:.1f}s"
            )

        visit_lines = []
        for v in summary["visit_log"]:
            ts     = datetime.fromtimestamp(v.enter_time).strftime("%H:%M:%S")
            status = "valid" if v.counted else f"too short ({v.dwell_seconds:.1f}s)"
            visit_lines.append(f"  {ts}  {v.station_name}  –  {v.dwell_seconds:.1f}s  [{status}]")

        raw_data = (
            f"Session duration      : {dur_str}\n"
            f"Patrol cycles done    : {summary['patrol_cycles']}\n"
            f"Total zone entries    : {summary['total_visits']}\n"
            f"Valid inspections     : {summary['counted_visits']}\n"
            f"Too-short visits      : {summary['short_dwell_visits']}\n"
            f"Never inspected       : "
            f"{', '.join(summary['never_visited']) if summary['never_visited'] else 'None'}\n"
            "\nPer-zone stats:\n" + "\n".join(zone_lines) +
            "\n\nVisit log:\n" + ("\n".join(visit_lines) if visit_lines else "  (no visits recorded)")
        )

        # ---- STEP 1: write raw stats immediately & flush ----
        raw_header = (
            f"\n{sep}\n"
            f"  PATROL SESSION SUMMARY\n"
            f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"{sep}\n\n"
            f"  RAW STATS\n"
            f"  {'-'*58}\n"
        )
        for line in raw_data.splitlines():
            raw_header += f"  {line}\n"
        raw_header += "\n"
        self._log_handle.write(raw_header)
        self._log_handle.flush()     # guaranteed on disk before Gemini call
        print(raw_header)

        # ---- STEP 2: call Gemini with a 30-second timeout ----
        prompt = (
            "You are a shopfloor supervisor reviewing a patrol inspector's CCTV monitoring data.\n"
            "Based on the data below, write a clear, concise paragraph (3–5 sentences) that a "
            "non-technical manager can read to understand how well the inspector did their job. "
            "Mention which zones were visited, how long they spent, whether they followed the route, "
            "any zones they missed or rushed through, and an overall assessment.\n"
            "Be direct and factual. Plain paragraph only — no bullet points, no tables.\n\n"
            f"{raw_data}"
        )

        print("  Generating AI assessment… ", end="", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self._call_gemini, prompt)
            try:
                ai_paragraph = future.result(timeout=30)
            except concurrent.futures.TimeoutError:
                ai_paragraph = "[Gemini timed out after 30 seconds — see raw stats above.]"
            except Exception as exc:
                ai_paragraph = f"[Gemini error: {exc}]"
        print("done.")

        # ---- STEP 3: append AI paragraph to log ----
        import textwrap
        ai_block = f"  AI ASSESSMENT\n  {'-'*58}\n"
        for line in textwrap.wrap(ai_paragraph, width=70):
            ai_block += f"  {line}\n"
        ai_block += f"{sep}\n"

        self._log_handle.write(ai_block)
        self._log_handle.flush()
        print(ai_block)

    # ------------------------------------------------------------------
    @staticmethod
    def _call_gemini(prompt: str) -> str:
        """Call the Gemini API and return the generated text."""
        try:
            import google.generativeai as genai
            from config import GEMINI_API_KEY, GEMINI_MODEL
            genai.configure(api_key=GEMINI_API_KEY)
            model  = genai.GenerativeModel(GEMINI_MODEL)
            result = model.generate_content(prompt)
            return result.text.strip()
        except ImportError:
            return "[Gemini not available — run: pip install google-generativeai]"
        except Exception as exc:
            return f"[Gemini error: {exc}]"

    def close(self) -> None:
        self._log_handle.write(
            f"Session ended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        )
        self._log_handle.close()
