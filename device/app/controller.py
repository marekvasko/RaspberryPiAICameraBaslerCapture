"""Trigger state machine + capture sessions.

AI camera detections -> (hand seen N consecutive frames) -> session starts -> Basler burst ->
session finalised on disk (with a `.complete` marker) -> picked up by the uploader.
"""
from __future__ import annotations

import json
import logging
import shutil
import socket
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2

from .aicam import FrameResult
from .basler import BaslerCamera, FrameWriter
from .config import ConfigStore

log = logging.getLogger(__name__)

COMPLETE = ".complete"
UPLOADED = ".uploaded"


class Session:
    def __init__(self, root: Path, device_id: str, reason: str):
        now = datetime.now(timezone.utc)
        self.id = f"{device_id}_{now.strftime('%Y%m%dT%H%M%S')}_{now.microsecond // 1000:03d}"
        self.dir = root / self.id
        self.frames_dir = self.dir / "frames"
        self.frames_dir.mkdir(parents=True)
        self.started = now
        self.reason = reason
        self.frames = 0
        self._pending = 0
        self._cv = threading.Condition()
        self._frames_f = open(self.dir / "frames.jsonl", "w")
        self._dets_f = open(self.dir / "detections.jsonl", "w")
        self._lock = threading.Lock()

    def frame_queued(self, meta: dict) -> None:
        with self._lock:
            self._frames_f.write(json.dumps(meta) + "\n")
        with self._cv:
            self._pending += 1
        self.frames += 1

    def frame_written(self) -> None:
        with self._cv:
            self._pending -= 1
            self._cv.notify_all()

    def log_detections(self, res: FrameResult) -> None:
        with self._lock:
            self._dets_f.write(json.dumps({
                "t_wall": res.t_wall, "t_mono": res.t_mono, "sensor_ts_ns": res.sensor_ts_ns,
                "detections": [d.as_dict() for d in res.detections]}) + "\n")

    def finalize(self, meta: dict) -> None:
        with self._cv:
            self._cv.wait_for(lambda: self._pending <= 0, timeout=120)
        with self._lock:
            self._frames_f.close()
            self._dets_f.close()
        (self.dir / "session.json").write_text(json.dumps(meta, indent=2, default=str))
        (self.dir / COMPLETE).touch()


class Controller:
    def __init__(self, store: ConfigStore, basler: BaslerCamera, aicam=None):
        self.store = store
        self.basler = basler
        self.aicam = aicam
        self.writer = FrameWriter()
        self.state = "idle"  # idle | capturing | cooldown | disabled | disk_full
        self.session: Session | None = None
        self.last_session: dict | None = None
        self.sessions_total = 0
        self._consecutive = 0
        self._absent = 0
        self._cooldown_until = 0.0
        self._stop_capture = threading.Event()
        self._lock = threading.Lock()
        self.hand_present = False
        self.best_score = 0.0
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def cfg(self):
        return self.store.config

    @property
    def root(self) -> Path:
        return Path(self.cfg.storage.root)

    # -- detections from the AI camera ------------------------------------
    def on_result(self, res: FrameResult) -> None:
        if not res.inference:  # no new network output on this camera frame
            return
        dcfg = self.cfg.detector
        hands = [d for d in res.detections if d.label in dcfg.trigger_labels
                 and d.score >= dcfg.confidence and d.area >= dcfg.min_box_area]
        self.hand_present = bool(hands)
        self.best_score = max((d.score for d in hands), default=0.0)
        if hands:
            self._consecutive += 1
            self._absent = 0
        else:
            self._consecutive = 0
            self._absent += 1

        sess = self.session
        if sess is not None:
            sess.log_detections(res)
            if (self.cfg.trigger.mode == "while_present"
                    and self._absent >= dcfg.release_frames):
                self._stop_capture.set()
            return
        if self._consecutive >= dcfg.consecutive_frames:
            self.start_session("hand_detected")

    # -- session lifecycle -------------------------------------------------
    def can_trigger(self) -> str | None:
        """Returns the reason a session cannot start, or None."""
        if not self.cfg.trigger.enabled:
            self.state = "disabled"
            return "trigger disabled"
        if self.free_gb() < self.cfg.storage.min_free_gb:
            self.state = "disk_full"
            return "not enough free disk space"
        if time.monotonic() < self._cooldown_until:
            self.state = "cooldown"
            return "cooling down"
        if self.state in ("disabled", "disk_full", "cooldown"):
            self.state = "idle"
        return None

    def start_session(self, reason: str, force: bool = False) -> str | None:
        with self._lock:
            if self.session is not None:
                return None
            why = self.can_trigger()
            # a manual trigger ignores "disabled"/cooldown, but never runs with a full disk
            if why and not (force and why in ("cooling down", "trigger disabled")):
                return None
            sess = Session(self.root, self.cfg.device_id, reason)
            self.session = sess
            self.state = "capturing"
            self._stop_capture.clear()
        threading.Thread(target=self._capture, args=(sess,), name="capture", daemon=True).start()
        return sess.id

    def stop_session(self) -> None:
        self._stop_capture.set()

    def _capture(self, sess: Session) -> None:
        cfg = self.cfg
        tcfg, bcfg = cfg.trigger, cfg.basler
        t_start = time.monotonic()
        log.info("session %s started (%s)", sess.id, sess.reason)
        snapshot = None
        if self.aicam is not None and cfg.storage.save_aicam_snapshot:
            frame, res = self.aicam.get_frame()
            if frame is not None:
                snapshot = frame
                cv2.imwrite(str(sess.dir / "aicam_trigger.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if res is not None:
                    sess.log_detections(res)

        def should_continue(n: int) -> bool:
            if self._stop_capture.is_set():
                return False
            if time.monotonic() - t_start >= tcfg.max_duration_s:
                return False
            if tcfg.mode == "burst":
                return n < tcfg.burst_frames
            return True

        stats: dict = {}
        error = None
        try:
            stats = self.basler.capture(bcfg, self.writer, sess.frames_dir, should_continue,
                                        sess.frame_queued, sess.frame_written)
        except Exception as e:
            log.exception("capture failed")
            error = str(e)
            self.basler.error = error
            self.basler.close()
        t_end = time.monotonic()
        meta = {
            "session_id": sess.id, "device_id": cfg.device_id, "hostname": socket.gethostname(),
            "reason": sess.reason, "started_utc": sess.started.isoformat(),
            "ended_utc": datetime.now(timezone.utc).isoformat(),
            "duration_s": round(t_end - t_start, 3), "frames": sess.frames,
            "error": error, "basler": {**self.basler.info, **stats},
            "aicam_snapshot": snapshot is not None, "config": cfg.model_dump(exclude={"upload"}),
        }
        sess.finalize(meta)
        log.info("session %s done: %d frames in %.1fs", sess.id, sess.frames, t_end - t_start)
        with self._lock:
            self.last_session = {k: meta[k] for k in ("session_id", "frames", "duration_s", "error", "reason")}
            self.sessions_total += 1
            self.session = None
            self._consecutive = 0
            self._cooldown_until = time.monotonic() + tcfg.cooldown_s
            self.state = "cooldown" if tcfg.cooldown_s > 0 else "idle"

    # -- storage -------------------------------------------------------------
    def free_gb(self) -> float:
        return shutil.disk_usage(self.root).free / 1e9

    def list_sessions(self, limit: int = 200) -> list[dict]:
        out = []
        for d in sorted((p for p in self.root.iterdir() if p.is_dir()), reverse=True)[:limit]:
            item = {"id": d.name, "complete": (d / COMPLETE).exists(),
                    "uploaded": (d / UPLOADED).exists(), "frames": None, "duration_s": None,
                    "error": None}
            meta = d / "session.json"
            if meta.exists():
                try:
                    m = json.loads(meta.read_text())
                    item.update(frames=m.get("frames"), duration_s=m.get("duration_s"),
                                error=m.get("error"), started_utc=m.get("started_utc"))
                except Exception:
                    pass
            out.append(item)
        return out

    def housekeeping(self) -> None:
        scfg = self.cfg.storage
        if scfg.keep_uploaded_days <= 0 and not scfg.delete_after_upload:
            return
        cutoff = time.time() - scfg.keep_uploaded_days * 86400
        for d in self.root.iterdir():
            marker = d / UPLOADED
            if not marker.exists():
                continue
            if scfg.delete_after_upload or (scfg.keep_uploaded_days > 0 and marker.stat().st_mtime < cutoff):
                shutil.rmtree(d, ignore_errors=True)
                log.info("deleted uploaded session %s", d.name)
