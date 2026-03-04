"""
server.py – FastAPI backend for the Patrol Inspector Monitoring System.

Runs the patrol engine in the background and serves:
- MJPEG video streams for each camera tile
- JSON state endpoints for the React dashboard
- POST endpoint to handle manual inspector assignment
"""

import asyncio
import cv2
import time
from typing import Dict, Optional, List
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import config
from patrol_monitor import PersonDetector, PatrolAnalyzer, AlertManager, StreamManager
from patrol_monitor.session_writer import SessionWriter


app = FastAPI(title="Patrol Monitor API")

# Enable CORS for the React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global State
# ---------------------------------------------------------------------------
class PatrolEngine:
    def __init__(self):
        self.stream_mgr = StreamManager()
        self.analyzer = PatrolAnalyzer()
        self.alert_mgr = AlertManager()
        self.session_writer = SessionWriter(self.analyzer)
        
        self.detector = None
        self.running = False
        self.frame_idx = 0
        self.fps_meter = _FPS()
        
        # We store the latest *annotated* frame bytes (JPEG) here for the MJPEG stream
        self.latest_jpegs: Dict[int, bytes] = {}

    def start(self):
        print("[Engine] Starting stream manager...")
        self.stream_mgr.open()
        print("[Engine] Starting session writer...")
        self.session_writer.start()
        
        try:
             self.detector = PersonDetector()
        except ImportError as e:
             print(f"[WARN] {e}. Running without detection.")

        self.running = True

    def stop(self):
        self.running = False
        self.session_writer.stop()
        self.stream_mgr.close()
        self.alert_mgr.print_and_log_summary(self.analyzer)
        self.alert_mgr.close()

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class ClickRequest(BaseModel):
    station_id: int
    x: int  # x coordinate relative to the video element bounds
    y: int  # y coordinate relative to the video element bounds
    width: int # width of the video element clicked
    height: int # height of the video element clicked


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

engine = PatrolEngine()

# ---------------------------------------------------------------------------
# Engine Background Task
# ---------------------------------------------------------------------------

async def engine_loop():
    """
    Asynchronous background task replacing the main OpenCV `while True` loop.
    Reads frames, runs YOLO, updates trackers/analyzers, and encodes frames to JPEG.
    """
    ordered_ids = [cfg.id for cfg in config.STATIONS]
    skip_frames = 1  # configurable arg in original main
    
    cam_frame_counts: Dict[int, int] = {cfg.id: 0 for cfg in config.STATIONS}

    while engine.running:
        start_time = time.time()
        frames = engine.stream_mgr.read_all()

        for sid, frame in frames.items():
            if frame is None:
                continue
            
            cam_frame_counts[sid] += 1
            if cam_frame_counts[sid] % skip_frames != 0:
                # Still encode the previous frame if we skip processing
                continue

            # Run detection & update tracker
            detections = engine.detector.detect(frame) if engine.detector else []
            engine.stream_mgr.update_tracking(sid, frame, detections)

            # Draw bounding boxes directly on the frame for the MJPEG stream
            state = engine.stream_mgr.cameras[sid]
            _draw_annotations(frame, state)
            
            # Encode to JPEG in memory
            ret, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ret:
                engine.latest_jpegs[sid] = jpeg.tobytes()

        engine.frame_idx += 1
        engine.fps_meter.tick()

        # Update Inspector State & Analyzer
        current_station_id: Optional[int] = None
        all_calibrated = all(engine.stream_mgr.cameras[sid].calibrated for sid in ordered_ids)

        if all_calibrated and not engine.analyzer.is_active:
             engine.analyzer.activate()

        if engine.analyzer.is_active:
             for sid in ordered_ids:
                 if engine.stream_mgr.cameras[sid].inspector_present:
                     current_station_id = sid
                     break

             engine.analyzer.update(current_station_id)
             engine.alert_mgr.ingest(engine.analyzer.pop_alerts())

        # Yield to event loop. Cap at ~30 FPS to save CPU
        elapsed = time.time() - start_time
        sleep_time = max(0, (1.0 / 30.0) - elapsed)
        await asyncio.sleep(sleep_time)


def _draw_annotations(frame, state):
    """Draw inspector/worker bounding boxes and trails directly onto the frame."""
    orig_h, orig_w = frame.shape[:2]
    
    for tid, track in state.tracker.tracks.items():
        if track.disappeared > 0:
             continue
            
        is_insp = (tid == state.inspector_track_id)
        is_worker = (tid in state.worker_track_ids)
        x1, y1, x2, y2 = track.bbox
        
        color = config.COLOR_INSPECTOR if is_insp else config.COLOR_WORKER
        thick = config.LINE_THICKNESS + 1 if is_insp else config.LINE_THICKNESS
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
        
        label = "INSPECTOR" if is_insp else ("W" if is_worker else "?")
        font = cv2.FONT_HERSHEY_SIMPLEX
        fs = config.FONT_SCALE * 1.5 # Scale up slightly for direct frame draw
        (tw, th), _ = cv2.getTextSize(label, font, fs, 2)
        
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 3), font, fs, (0, 0, 0), 2)
        
    # Draw trail for inspector
    if state.inspector_track_id is not None:
        insp = state.tracker.tracks.get(state.inspector_track_id)
        if insp:
             pts = list(insp.centroid_history)
             for i in range(1, len(pts)):
                 p1 = pts[i-1]
                 p2 = pts[i]
                 alpha = i / len(pts)
                 col = (0, int(255 * alpha), int(255 * (1 - alpha)))
                 cv2.line(frame, p1, p2, col, 3)

# ---------------------------------------------------------------------------
# FastAPI Lifecycle
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup_event():
    engine.start()
    # Schedule the engine loop to run in the background
    asyncio.create_task(engine_loop())

@app.on_event("shutdown")
def shutdown_event():
    engine.stop()


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/state")
def get_state():
    """Returns the current state of cameras, alerts, and formatting metadata."""
    
    # Bundle cameras 
    cameras = []
    for cfg in config.STATIONS:
        state = engine.stream_mgr.cameras.get(cfg.id)
        if state:
             calibrating = not state.calibrated
             remain = max(0, config.CALIBRATION_SECONDS - (time.time() - state.start_time)) if calibrating else 0
             cameras.append({
                 "id": state.station_id,
                 "name": state.station_name,
                 "calibrating": calibrating,
                 "calibration_remain": round(remain, 1),
                 "inspector_present": state.inspector_present
             })
             
    # Active visible alerts from the alert_mgr queue
    alerts = []
    for alert, color in reversed(engine.alert_mgr.active_display_alerts()):
         alerts.append({
             "id": id(alert),
             "message": alert.message,
             "color": f"rgb({color[2]},{color[1]},{color[0]})" # BGR to RGB
         })
         
    # Route info
    route_info = {
         "active": engine.analyzer.is_active,
         "route": config.EXPECTED_PATROL_ROUTE,
         "pointer_idx": engine.analyzer.route_pointer if engine.analyzer.is_active else 0,
         "cycles": engine.analyzer.cycle_count if engine.analyzer.is_active else 0
    }

    return {
        "engine": {
             "running": engine.running,
             "fps": round(engine.fps_meter.fps, 1),
             "frame": engine.frame_idx
        },
        "cameras": cameras,
        "station_status": engine.analyzer.station_status(), # Array of {id, name, gap_sec, overdue}
        "alerts": alerts,
        "route_info": route_info
    }


@app.post("/api/assign_inspector")
def assign_inspector(req: ClickRequest):
    """
    Accepts click coordinates relative to the video element bounds in the browser.
    Maps it to the original frame coordinates and assigns the closest track as the inspector.
    """
    station_id = req.station_id
    state = engine.stream_mgr.cameras.get(station_id)
    frame = engine.stream_mgr.read_all().get(station_id)
    
    if not state or frame is None:
         raise HTTPException(status_code=400, detail="Invalid station or camera offline.")
         
    orig_h, orig_w = frame.shape[:2]
    
    # Map frontend CSS coordinates (x,y out of width,height) to underlying pixel space
    orig_x = int(req.x * orig_w / req.width)
    orig_y = int(req.y * orig_h / req.height)
    
    best_tid = None
    best_area = float("inf")
    
    for tid, track in state.tracker.tracks.items():
         if track.disappeared > 0:
              continue
         x1, y1, x2, y2 = track.bbox
         if x1 <= orig_x <= x2 and y1 <= orig_y <= y2:
              area = (x2 - x1) * (y2 - y1)
              if area < best_area:
                  best_area = area
                  best_tid = tid
                  
    if best_tid is not None:
         state.worker_track_ids.discard(best_tid)
         state.inspector_track_id = best_tid
         print(f"[Override] Inspector manually set to Track #{best_tid} in S{station_id}")
         return {"success": True, "designated_track": best_tid}
         
    return {"success": False, "detail": "No person detected at those coordinates."}


@app.post("/api/reset_inspector")
def reset_inspector():
    """Clears all manual inspector assignments across all cameras."""
    for state in engine.stream_mgr.cameras.values():
         state.inspector_track_id = None
    engine.analyzer.is_active = False
    return {"success": True}

@app.get("/api/summary")
def get_summary():
    """Generates the final session stat summary."""
    try:
         raw_summary = engine.analyzer.generate_summary()
         # Format the summary for React consumption
         formatted_stats = {
              "duration": round(raw_summary["session_duration_sec"], 1),
              "cycles": raw_summary["patrol_cycles"],
              "total": raw_summary["total_visits"],
              "valid": raw_summary["counted_visits"],
              "short": raw_summary["short_dwell_visits"],
              "missed": raw_summary["never_visited"]
         }
         # Clean up visit log for serialization
         visit_log = []
         for v in raw_summary["visit_log"]:
              visit_log.append({
                  "station": v.station_name,
                  "dwell": round(v.dwell_seconds, 1),
                  "counted": v.counted
              })
              
         return {
             "success": True, 
             "stats": formatted_stats,
             "log": visit_log
         }
    except Exception as e:
         return {"success": False, "error": str(e)}


# ---------------------------------------------------------------------------
# MJPEG Streaming
# ---------------------------------------------------------------------------

async def _mjpeg_generator(station_id: int):
    """Yields JPEG frames endlessly for a specific camera."""
    while engine.running:
        jpeg = engine.latest_jpegs.get(station_id)
        if jpeg:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n')
        # Rate limit stream to ~15fps so we don't saturate network
        await asyncio.sleep(1/15)

@app.get("/api/video/{station_id}")
def video_feed(station_id: int):
    """Endpoint serving real-time MJPEG stream for a given station."""
    if station_id not in engine.stream_mgr.cameras:
        raise HTTPException(status_code=404, detail="Station not found")
        
    return StreamingResponse(
        _mjpeg_generator(station_id),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

if __name__ == "__main__":
    import uvicorn
    # Optional debugging runner
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
