"""Entry point: wires AI camera -> controller -> Basler -> uploader, and serves the web UI/API."""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse

from .aicam import AICamera
from .basler import BaslerCamera
from .config import ConfigStore
from .controller import Controller
from .uploader import Uploader

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("picapture")

STARTED = time.time()
store = ConfigStore(os.environ.get("CONFIG_PATH", "/config/config.yaml"))
basler = BaslerCamera()
controller = Controller(store, basler)
aicam = AICamera(lambda: store.config.detector, controller.on_result)
controller.aicam = aicam
uploader = Uploader(store, controller)


def _on_config_change(old, new) -> None:
    if old.detector.model_path != new.detector.model_path or old.detector.frame_rate != new.detector.frame_rate:
        log.info("detector model/frame-rate changed, restarting AI camera")
        threading.Thread(target=aicam.restart, daemon=True).start()
    if old.basler.serial != new.basler.serial:
        basler.close()
    Path(new.storage.root).mkdir(parents=True, exist_ok=True)
    uploader.kick()


store.on_change(_on_config_change)


def _background() -> None:
    while True:
        store.poll_file()
        controller.can_trigger() if controller.session is None else None
        if basler.cam is None and controller.session is None:
            try:
                basler.open(store.config.basler)
            except Exception as e:
                basler.error = str(e)
        time.sleep(2)


app = FastAPI(title="Pi capture device")
STATIC = Path(__file__).parent / "static"


@app.on_event("startup")
def _startup() -> None:
    if os.environ.get("DISABLE_AICAM") != "1":
        aicam.start()
    uploader.start()
    threading.Thread(target=_background, daemon=True).start()


def _cpu_temp() -> float | None:
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except Exception:
        return None


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    cfg = store.config
    _, res = aicam.get_frame()
    sess = controller.session
    return {
        "device_id": cfg.device_id, "uptime_s": round(time.time() - STARTED), "cpu_temp_c": _cpu_temp(),
        "state": controller.state, "hand_present": controller.hand_present,
        "best_score": round(controller.best_score, 3),
        "aicam": {"status": aicam.status, "error": aicam.error, "fps": round(aicam.fps, 1),
                  "inference_fps": round(aicam.inference_fps, 1),
                  "model": aicam.model_path,
                  "detections": [d.as_dict() for d in res.detections] if res else []},
        "basler": {"status": basler.status, "error": basler.error, **basler.info},
        "session": {"id": sess.id, "frames": sess.frames} if sess else None,
        "last_session": controller.last_session, "sessions_total": controller.sessions_total,
        "writer": {"pending": controller.writer.pending(), "written": controller.writer.written,
                   "errors": controller.writer.errors},
        "storage": {"root": cfg.storage.root, "free_gb": round(controller.free_gb(), 2)},
        "upload": {"enabled": cfg.upload.enabled, "url": cfg.upload.url, "status": uploader.status,
                   "pending": uploader.pending, "current": uploader.current,
                   "bytes_sent": uploader.bytes_sent, "last_error": uploader.last_error,
                   "last_upload": uploader.last_upload, "uploaded_total": uploader.uploaded_total},
    }


def _redact(d: dict) -> dict:
    d = dict(d)
    d["upload"] = {**d["upload"], "token": "***" if d["upload"]["token"] else ""}
    return d


@app.get("/api/config")
def get_config():
    return _redact(store.config.model_dump())


@app.get("/api/config.yaml", response_class=Response)
def get_config_yaml():
    return Response(yaml.safe_dump(_redact(store.config.model_dump()), sort_keys=False),
                    media_type="text/yaml")


@app.put("/api/config")
async def put_config(request: Request):
    raw = await request.body()
    try:
        if "yaml" in request.headers.get("content-type", ""):
            data = yaml.safe_load(raw) or {}
        else:
            data = await request.json()
        if data.get("upload", {}).get("token") in ("***", None):  # keep the stored secret
            data.setdefault("upload", {})["token"] = store.config.upload.token
        new = store.update(data)
    except Exception as e:
        raise HTTPException(400, f"invalid config: {e}")
    return _redact(new.model_dump())


@app.post("/api/trigger")
def manual_trigger():
    sid = controller.start_session("manual", force=True)
    if sid is None:
        why = controller.can_trigger()
        raise HTTPException(409, why if why == "not enough free disk space" else "a session is already running")
    return {"session_id": sid}


@app.post("/api/stop")
def stop():
    controller.stop_session()
    return {"ok": True}


@app.get("/api/sessions")
def sessions():
    return controller.list_sessions()


@app.post("/api/upload/retry")
def retry_upload():
    uploader.kick()
    return {"ok": True}


def _draw(frame: np.ndarray, res) -> np.ndarray:
    img = frame[:, :, :3].copy()  # picamera2 "RGB888" is B,G,R in memory = OpenCV order
    h, w = img.shape[:2]
    dcfg = store.config.detector
    for d in (res.detections if res else []):
        trig = d.label in dcfg.trigger_labels and d.score >= dcfg.confidence and d.area >= dcfg.min_box_area
        color = (0, 220, 0) if trig else (0, 165, 255) if d.label in dcfg.trigger_labels else (160, 160, 160)
        x0, y0, x1, y1 = (int(d.box[0] * w), int(d.box[1] * h), int(d.box[2] * w), int(d.box[3] * h))
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
        cv2.putText(img, f"{d.label} {d.score:.2f}", (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, color, 1, cv2.LINE_AA)
    if controller.session is not None:
        cv2.circle(img, (16, 16), 8, (0, 0, 255), -1)
    return img


@app.get("/api/aicam.mjpg")
def aicam_stream():
    def gen():
        while True:
            frame, res = aicam.get_frame()
            if frame is not None:
                ok, jpg = cv2.imencode(".jpg", _draw(frame, res), [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
            time.sleep(1 / store.config.detector.preview_fps)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=f")


@app.post("/api/basler/snapshot")
def basler_snapshot():
    """Grab a few frames with the current settings so the auto functions settle; updates last.jpg."""
    if controller.session is not None:
        raise HTTPException(409, "a session is running")
    try:
        settings = basler.snapshot(store.config.basler)
    except Exception as e:
        basler.close()
        raise HTTPException(500, f"snapshot failed: {e}")
    keys = ("exposure_us", "gain_db", "auto_roi_px", "auto_roi_norm", "width", "height")
    return {k: settings.get(k) for k in keys}


@app.get("/api/basler/last.jpg")
def basler_last():
    if basler.last_frame is None:
        raise HTTPException(404, "no Basler frame captured yet")
    ok, jpg = cv2.imencode(".jpg", basler.last_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return Response(jpg.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def run() -> None:
    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8080")),
                log_level="warning")


if __name__ == "__main__":
    run()
