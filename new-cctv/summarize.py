"""
summarize.py – Standalone post-session summary generator
=========================================================

Run this script AFTER quitting the patrol monitor to generate a
human-readable AI summary of the session and append it to patrol_alerts.log.

    python summarize.py

It reads  session_data.json  (written continuously by the monitor while it
runs) so it works even when the main process exits via SIGABRT / SIGKILL.

Optional flags
--------------
    --no-gemini   Print raw stats only (skip Gemini AI call)
    --json FILE   Point to a different session data JSON file
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path


# ---------------------------------------------------------------------------
DEFAULT_JSON  = "session_data.json"
DEFAULT_LOG   = "patrol_alerts.log"


def load_session(json_path: str) -> dict:
    p = Path(json_path)
    if not p.exists():
        print(f"[ERROR] Session data file not found: {json_path}")
        print("        Make sure the patrol monitor was running and created that file.")
        sys.exit(1)
    with open(p) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
def format_duration(seconds: float) -> str:
    td = timedelta(seconds=int(seconds))
    h, rem = divmod(td.seconds, 3600)
    m, s   = divmod(rem, 60)
    if td.days or h:
        return f"{td.days * 24 + h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


# ---------------------------------------------------------------------------
def build_raw_report(data: dict) -> str:
    lines: list[str] = []
    sep = "=" * 62

    lines.append(sep)
    lines.append("   PATROL SESSION SUMMARY")
    lines.append(f"   Session start : {data.get('session_start', 'N/A')}")
    lines.append(f"   Written at    : {data.get('written_at', 'N/A')}")
    lines.append(f"   Duration      : {format_duration(data.get('session_duration_sec', 0))}")
    lines.append(sep)

    lines.append(f"   Inspector active         : {'Yes' if data.get('is_active') else 'No'}")
    lines.append(f"   Patrol cycles completed  : {data.get('patrol_cycles', 0)}")
    lines.append(f"   Total station visits     : {data.get('total_visits', 0)}")
    lines.append(f"   Counted visits           : {data.get('counted_visits', 0)}")
    lines.append(f"   Too-short (uncounted)    : {data.get('short_dwell_visits', 0)}")

    never = data.get("never_visited", [])
    if never:
        lines.append(f"   Never visited            : {', '.join(never)}")
    else:
        lines.append("   Never visited            : (none — all stations covered)")

    lines.append("")
    lines.append("  Per-Station Breakdown")
    lines.append("  " + "-" * 58)

    for sid, st in sorted(data.get("station_stats", {}).items(), key=lambda x: int(x[0])):
        avg_str = (
            f"{st['avg_dwell']:.1f}s avg dwell"
            if st["counted"] else "no counted visits"
        )
        lines.append(
            f"   {st['name']:<20} "
            f"visits={st['visits']:>2}  counted={st['counted']:>2}  {avg_str}"
        )

    visit_log = data.get("visit_log", [])
    if visit_log:
        lines.append("")
        lines.append("  Visit Timeline")
        lines.append("  " + "-" * 58)
        for v in visit_log:
            mark = "✓" if v.get("counted") else "✗"
            lines.append(
                f"   [{mark}] {v.get('enter_str','?')}  "
                f"{v.get('station_name','?'):<20}  "
                f"dwell={v.get('dwell_sec', 0):.1f}s"
            )

    lines.append(sep)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
def call_gemini(data: dict, api_key: str, model: str) -> str:
    """Call Gemini API and return a plain-English paragraph summary."""
    try:
        import google.generativeai as genai
    except ImportError:
        return "(google-generativeai not installed — run: pip install google-generativeai)"

    prompt_lines = [
        "You are a security supervisor reviewing a CCTV patrol log.",
        "Write a concise 2-3 paragraph plain-English report for management.",
        "Mention patrol cycles completed, any stations that were missed or visited",
        "out of order, very short dwell times, and an overall compliance assessment.",
        "",
        "Session data:",
        f"  Session start     : {data.get('session_start')}",
        f"  Duration          : {format_duration(data.get('session_duration_sec', 0))}",
        f"  Inspector active  : {'Yes' if data.get('is_active') else 'No'}",
        f"  Patrol cycles     : {data.get('patrol_cycles', 0)}",
        f"  Total visits      : {data.get('total_visits', 0)}",
        f"  Counted visits    : {data.get('counted_visits', 0)}",
        f"  Too-short visits  : {data.get('short_dwell_visits', 0)}",
        f"  Never visited     : {data.get('never_visited', [])}",
        "",
        "Per-station stats:",
    ]
    for sid, st in sorted(data.get("station_stats", {}).items(), key=lambda x: int(x[0])):
        prompt_lines.append(
            f"  {st['name']}: visits={st['visits']}, counted={st['counted']}, "
            f"avg_dwell={st['avg_dwell']:.1f}s"
        )

    visit_log = data.get("visit_log", [])
    if visit_log:
        prompt_lines.append("")
        prompt_lines.append("Visit timeline:")
        for v in visit_log[-30:]:   # cap at 30 entries
            mark = "OK" if v.get("counted") else "SHORT"
            prompt_lines.append(
                f"  [{mark}] {v.get('enter_str','?')} {v.get('station_name','?')} "
                f"dwell={v.get('dwell_sec', 0):.1f}s"
            )

    prompt = "\n".join(prompt_lines)

    try:
        genai.configure(api_key=api_key)
        gemini_model = genai.GenerativeModel(model)
        response = gemini_model.generate_content(
            prompt,
            generation_config={"temperature": 0.4, "max_output_tokens": 512},
        )
        return response.text.strip()
    except Exception as exc:
        return f"(Gemini API error: {exc})"


# ---------------------------------------------------------------------------
def append_to_log(text: str, log_path: str) -> None:
    with open(log_path, "a") as f:
        f.write("\n" + text + "\n")
    print(f"\n[Saved] Summary appended to {log_path}")


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Post-session patrol summary generator")
    ap.add_argument("--json",      default=DEFAULT_JSON, metavar="FILE",
                    help=f"Session data JSON file (default: {DEFAULT_JSON})")
    ap.add_argument("--log",       default=DEFAULT_LOG,  metavar="FILE",
                    help=f"Log file to append to (default: {DEFAULT_LOG})")
    ap.add_argument("--no-gemini", action="store_true",
                    help="Skip Gemini AI call, print raw stats only")
    args = ap.parse_args()

    # --- Load data ---
    print(f"Loading session data from {args.json} …")
    data = load_session(args.json)
    print(f"  Session: {data.get('session_start')}  |  "
          f"Duration: {format_duration(data.get('session_duration_sec', 0))}  |  "
          f"Written: {data.get('written_at')}")

    # --- Raw stats ---
    raw_report = build_raw_report(data)
    print(raw_report)
    append_to_log(raw_report, args.log)

    # --- Gemini AI summary ---
    if not args.no_gemini:
        try:
            from config import GEMINI_API_KEY, GEMINI_MODEL
        except ImportError:
            GEMINI_API_KEY = ""
            GEMINI_MODEL   = "gemini-2.5-flash"

        if not GEMINI_API_KEY:
            print("\n[Skipping Gemini] GEMINI_API_KEY not set in config.py")
            return

        print("\nGenerating AI summary via Gemini … (this may take a few seconds)")
        ai_text = call_gemini(data, GEMINI_API_KEY, GEMINI_MODEL)

        ai_block = (
            "\n" + "─" * 62 + "\n"
            "  AI SUMMARY (Gemini)\n"
            + "─" * 62 + "\n"
            + ai_text + "\n"
            + "─" * 62
        )
        print(ai_block)
        append_to_log(ai_block, args.log)


if __name__ == "__main__":
    main()
