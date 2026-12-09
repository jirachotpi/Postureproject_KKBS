import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from posture_engine import PostureMonitorApp

NO_CACHE = {"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"}


class SettingsUpdate(BaseModel):
    slump_threshold: Optional[float] = Field(default=None, gt=0, le=90)
    fhp_threshold: Optional[float] = Field(default=None, gt=0, le=1)


class CameraUpdate(BaseModel):
    source: str = Field(min_length=1)


monitor = PostureMonitorApp()
current_processed_frame = None
frame_lock = threading.Lock()
camera_status = {"source": None, "online": False, "last_frame_at": None}


def to_python(obj):
    """แปลง numpy type / object แปลก ๆ ให้เป็น JSON-safe"""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_python(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def placeholder_frame(message: str):
    """Grey frame shown in /video_feed while no camera image is available."""
    frame = np.full((480, 640, 3), 30, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, _), _ = cv2.getTextSize(message, font, 0.7, 2)
    cv2.putText(frame, message, ((640 - tw) // 2, 240), font, 0.7, (180, 180, 180), 2, cv2.LINE_AA)
    return frame


def cv_background_thread():
    global current_processed_frame
    last_source = None
    cap = None

    print("[cv_background_thread] Started")

    while True:
        source = str(monitor.config.data.get("camera_source", "0"))

        # Reconnect if source changed or cap is not initialized
        if source != last_source or cap is None or not cap.isOpened():
            if cap:
                cap.release()

            print(f"[cv_background_thread] Opening camera source: {source}")
            camera_status.update(source=source, online=False)
            try:
                # Try as integer index first if it's a digit
                cam_id = int(source) if source.strip().isdigit() else source
                cap = cv2.VideoCapture(cam_id)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                last_source = source
            except Exception as e:
                print(f"[cv_background_thread] Error opening source {source}: {e}")
                time.sleep(2)
                continue

        success, frame = cap.read()
        if not success:
            # Camera missing, busy or unplugged: show a placeholder and retry
            print(f"[cv_background_thread] Failed to read from {source}")
            camera_status["online"] = False
            with frame_lock:
                current_processed_frame = placeholder_frame(f"No signal from camera {source}")
            cap.release()
            cap = None
            time.sleep(1)
            continue

        camera_status.update(online=True, last_frame_at=time.time())
        try:
            processed = monitor.process_frame(frame)
            with frame_lock:
                current_processed_frame = processed.copy()
        except Exception as e:
            print(f"[cv_background_thread] Frame process error: {e}")
            time.sleep(0.05)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Start the camera loop however the app is launched (python main.py or uvicorn main:app)
    if os.getenv("POSTURE_DISABLE_CAMERA") != "1":
        threading.Thread(target=cv_background_thread, daemon=True).start()
    yield


app = FastAPI(title="NangTrong Posture API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    """Backend, camera and storage status for the dashboard's status pill."""
    return JSONResponse(
        content={
            "status": "ok",
            "camera": dict(camera_status),
            "storage": monitor.stats.backend,
            "is_calibrated": bool(monitor.thresholds.is_calibrated),
        },
        headers=NO_CACHE,
    )


@app.get("/status")
async def get_status():
    try:
        data = {
            "state":          str(to_python(monitor.current_state)),
            "risk_score":     round(float(to_python(monitor.current_risk_score) or 0.0), 1),
            "metric_scores":  to_python(monitor.current_metric_scores),
            "metric_states":  to_python(monitor.current_metric_states),
            "fhp_ratio":      round(float(to_python(monitor.current_fhp_ratio) or 0.0), 3),
            "slump_angle":    round(float(to_python(monitor.current_slump_angle) or 0.0), 1),
            "arm_raise_angle":round(float(to_python(monitor.current_arm_raise) or 0.0), 1),
            "arm_elbow_angle":round(float(to_python(monitor.current_arm_elbow) or 0.0), 1),
            "shoulder_sym":   round(float(to_python(monitor.current_shoulder_sym) or 0.0), 4),
            "cva_angle":      round(float(to_python(monitor.current_cva) or 0.0), 1),
            "camera_side_on": bool(monitor.camera_side_on),
            "is_calibrated":  bool(monitor.thresholds.is_calibrated),
            "is_calibrating": bool(monitor.is_calibrating),
            "is_standing":    bool(to_python(monitor.is_user_standing)),
            "camera_online":  bool(camera_status["online"]),
        }
        return JSONResponse(content=to_python(data), headers=NO_CACHE)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/calibrate")
async def trigger_calibration():
    monitor.start_calibration()
    return {"status": "success", "message": "Calibration started for 5 seconds"}


@app.get("/settings")
async def get_settings():
    return JSONResponse(content=to_python(monitor.config.data), headers=NO_CACHE)


@app.post("/settings")
async def update_settings(payload: SettingsUpdate):
    data = payload.model_dump(exclude_none=True)
    monitor.apply_config(data)
    return {"status": "success", "settings": to_python(monitor.config.data)}


@app.post("/camera")
async def update_camera(payload: CameraUpdate):
    source = payload.source.strip()
    monitor.config.save({"camera_source": source})
    return {"status": "success", "message": f"Camera source updated to {source}"}


@app.get("/statistics")
async def get_stats():
    """สถิติของวันนี้ (วินาทีในแต่ละสถานะ)"""
    try:
        return JSONResponse(content=to_python(monitor.stats.today()), headers=NO_CACHE)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


def summarize_day(day: dict) -> dict:
    total = day.get("total_sitting_seconds", 0)
    states = day.get("states", {})
    good_sec = states.get("GOOD", 0)
    return {
        "total_sitting_seconds": total,
        "states": states,
        "ergonomic_score": round((good_sec / total * 100) if total > 0 else 0, 1),
        "breakdown": {
            state: round((sec / total * 100) if total > 0 else 0, 1)
            for state, sec in states.items()
        },
        "last_updated": day.get("last_updated"),
    }


@app.get("/history")
async def get_history():
    """ประวัติทุกวัน พร้อม ergonomic score และสัดส่วนเวลาในแต่ละสถานะ"""
    try:
        days = monitor.stats.history()
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
    result = {date_id: summarize_day(day) for date_id, day in days.items()}
    return JSONResponse(content=to_python(result), headers=NO_CACHE)


@app.get("/video_feed")
async def video_feed():
    def generate():
        while True:
            with frame_lock:
                frame = None if current_processed_frame is None else current_processed_frame.copy()

            if frame is None:
                time.sleep(0.03)
                continue

            ok, buffer = cv2.imencode(".jpg", frame)
            if not ok:
                time.sleep(0.03)
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
            time.sleep(0.04)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8000")))
