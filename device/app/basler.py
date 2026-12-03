"""Basler (pylon / USB3 Vision) camera: burst capture with a background writer pool."""
from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .config import BaslerConfig

log = logging.getLogger(__name__)

# pylon Bayer naming -> OpenCV conversion (OpenCV's *RGGB* style aliases match pylon naming).
_DEBAYER = {
    "BayerRG8": cv2.COLOR_BayerRGGB2BGR, "BayerBG8": cv2.COLOR_BayerBGGR2BGR,
    "BayerGR8": cv2.COLOR_BayerGRBG2BGR, "BayerGB8": cv2.COLOR_BayerGBRG2BGR,
}


class FrameWriter:
    """Thread pool that encodes and writes frames; capture never blocks on disk/encoding."""

    def __init__(self, max_queue: int = 400):
        self.q: queue.Queue = queue.Queue(maxsize=max_queue)
        self._threads: list[threading.Thread] = []
        self.written = 0
        self.errors = 0

    def ensure_threads(self, n: int) -> None:
        self._threads = [t for t in self._threads if t.is_alive()]
        while len(self._threads) < n:
            t = threading.Thread(target=self._work, name=f"writer{len(self._threads)}", daemon=True)
            t.start()
            self._threads.append(t)

    def submit(self, path: Path, arr: np.ndarray, pixel_format: str, cfg: BaslerConfig,
               done: Callable[[], None]) -> None:
        self.q.put((path, arr, pixel_format, cfg, done))

    def pending(self) -> int:
        return self.q.qsize()

    def _work(self) -> None:
        while True:
            path, arr, pf, cfg, done = self.q.get()
            try:
                self._write(path, arr, pf, cfg)
                self.written += 1
            except Exception:
                self.errors += 1
                log.exception("failed to write %s", path)
            finally:
                done()
                self.q.task_done()

    @staticmethod
    def _write(path: Path, arr: np.ndarray, pf: str, cfg: BaslerConfig) -> None:
        if cfg.save_format == "raw":
            ok = cv2.imwrite(str(path.with_suffix(".png")), arr,
                             [cv2.IMWRITE_PNG_COMPRESSION, cfg.png_compression])
        else:
            if pf in _DEBAYER:
                img = cv2.cvtColor(arr, _DEBAYER[pf])
            elif pf == "RGB8" or pf == "RGB8Packed":
                img = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            else:  # Mono8 / BGR8
                img = arr
            if cfg.save_format == "jpg":
                ok = cv2.imwrite(str(path.with_suffix(".jpg")), img,
                                 [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])
            else:
                ok = cv2.imwrite(str(path.with_suffix(".png")), img,
                                 [cv2.IMWRITE_PNG_COMPRESSION, cfg.png_compression])
        if not ok:
            raise IOError(f"cv2.imwrite failed for {path}")


def _set(cam, name: str, value) -> bool:
    """Set a GenICam node if it exists and is writable."""
    try:
        node = getattr(cam, name)
        if not node.IsWritable():
            return False
        node.Value = value
        return True
    except Exception as e:  # node missing on this model / value out of range
        log.debug("could not set %s=%s: %s", name, value, e)
        return False


def _get(cam, name: str, default=None):
    try:
        node = getattr(cam, name)
        return node.Value if node.IsReadable() else default
    except Exception:
        return default


def _set_int(cam, name: str, value: float) -> int | None:
    """Set an integer node clamped to [min, max] and rounded down to its increment."""
    try:
        node = getattr(cam, name)
        lo, hi, inc = node.Min, node.Max, max(1, node.Inc)
        v = int(min(max(value, lo), hi))
        v = lo + ((v - lo) // inc) * inc
        node.Value = v
        return v
    except Exception as e:
        log.debug("could not set %s=%s: %s", name, value, e)
        return None


def _apply_auto_roi(cam, cfg: BaslerConfig) -> dict:
    """Configure AutoFunctionROI1 from the normalised ROI (ROI2 is disabled).

    The auto-function ROI is in sensor coordinates; the image ROI sits at OffsetX/OffsetY inside the sensor."""
    r = cfg.auto_roi
    ox, oy = _get(cam, "OffsetX", 0) or 0, _get(cam, "OffsetY", 0) or 0
    W, H = _get(cam, "Width", 0) or 0, _get(cam, "Height", 0) or 0
    if r.enabled:
        x, y = r.x * W, r.y * H
        w, h = min(r.w, 1 - r.x) * W, min(r.h, 1 - r.y) * H
    else:
        x, y, w, h = 0, 0, W, H
    if not _set(cam, "AutoFunctionROISelector", "ROI2"):
        return {}
    _set(cam, "AutoFunctionROIUseBrightness", False)
    _set(cam, "AutoFunctionROIUseWhiteBalance", False)
    _set(cam, "AutoFunctionROISelector", "ROI1")
    _set_int(cam, "AutoFunctionROIOffsetX", 0)  # shrink offsets first so any width/height is legal
    _set_int(cam, "AutoFunctionROIOffsetY", 0)
    pw = _set_int(cam, "AutoFunctionROIWidth", w)
    ph = _set_int(cam, "AutoFunctionROIHeight", h)
    px = _set_int(cam, "AutoFunctionROIOffsetX", ox + x)
    py = _set_int(cam, "AutoFunctionROIOffsetY", oy + y)
    _set(cam, "AutoFunctionROIUseBrightness", bool(r.use_for_brightness or not r.enabled))
    _set(cam, "AutoFunctionROIUseWhiteBalance", bool(r.use_for_white_balance or not r.enabled))
    if None in (pw, ph, px, py) or not W or not H:
        return {}
    ix, iy = px - ox, py - oy  # back to image coordinates
    return {"auto_roi_px": [ix, iy, pw, ph],
            "auto_roi_norm": [round(ix / W, 4), round(iy / H, 4), round(pw / W, 4), round(ph / H, 4)],
            "auto_roi_enabled": r.enabled}


class BaslerCamera:
    def __init__(self) -> None:
        self.cam = None
        self.info: dict = {}
        self.status = "disconnected"
        self.error: str | None = None
        self.last_frame: np.ndarray | None = None  # small BGR preview of last captured frame
        self.last_pixel_format = ""
        self._lock = threading.Lock()
        self.grab_lock = threading.Lock()  # one grabber at a time (session capture vs. UI snapshot)

    # -- connection --------------------------------------------------------
    def open(self, cfg: BaslerConfig) -> None:
        from pypylon import pylon

        with self._lock:
            if self.cam is not None and self.cam.IsOpen():
                return
            tlf = pylon.TlFactory.GetInstance()
            devices = tlf.EnumerateDevices()
            if cfg.serial:
                devices = [d for d in devices if d.GetSerialNumber() == cfg.serial]
            if not devices:
                self.status, self.error = "disconnected", "no Basler camera found"
                raise RuntimeError(self.error)
            dev = devices[0]
            self.cam = pylon.InstantCamera(tlf.CreateDevice(dev))
            self.cam.Open()
            self.cam.MaxNumBuffer.Value = 64
            self.info = {
                "model": dev.GetModelName(), "serial": dev.GetSerialNumber(),
                "width": _get(self.cam, "Width"), "height": _get(self.cam, "Height"),
                "pixel_formats": list(self.cam.PixelFormat.Symbolics),
            }
            self.status, self.error = "ready", None
            log.info("Basler connected: %s", self.info)

    def close(self) -> None:
        with self._lock:
            if self.cam is not None:
                try:
                    if self.cam.IsGrabbing():
                        self.cam.StopGrabbing()
                    self.cam.Close()
                except Exception:
                    pass
            self.cam = None
            self.status = "disconnected"

    def apply(self, cfg: BaslerConfig) -> dict:
        cam = self.cam
        if cfg.pixel_format:
            _set(cam, "PixelFormat", cfg.pixel_format)
        if cfg.exposure_us is None:
            _set(cam, "ExposureAuto", "Continuous")
        else:
            _set(cam, "ExposureAuto", "Off")
            _set(cam, "ExposureTime", float(cfg.exposure_us))
        if cfg.gain_db is None:
            _set(cam, "GainAuto", "Continuous")
        else:
            _set(cam, "GainAuto", "Off")
            _set(cam, "Gain", float(cfg.gain_db))
        if cfg.white_balance_auto and "Bayer" in str(_get(cam, "PixelFormat", "")):
            _set(cam, "BalanceWhiteAuto", "Continuous")
        _set(cam, "AutoTargetBrightness", float(cfg.auto_target_brightness))
        _set(cam, "AutoFunctionProfile", cfg.auto_profile)
        _set(cam, "AutoExposureTimeUpperLimit", float(cfg.auto_exposure_max_us))
        _set(cam, "AutoGainUpperLimit", float(cfg.auto_gain_max_db))
        roi = _apply_auto_roi(cam, cfg)
        _set(cam, "AcquisitionFrameRateEnable", True)
        _set(cam, "AcquisitionFrameRate", float(cfg.fps))
        settings = {
            "pixel_format": _get(cam, "PixelFormat"),
            "exposure_us": _get(cam, "ExposureTime"),
            "gain_db": _get(cam, "Gain"),
            "fps_requested": cfg.fps,
            "fps_resulting": _get(cam, "ResultingFrameRate"),
            "width": _get(cam, "Width"), "height": _get(cam, "Height"),
            "temperature_c": _get(cam, "DeviceTemperature"),
            "auto_exposure_max_us": _get(cam, "AutoExposureTimeUpperLimit"),
            "auto_target_brightness": _get(cam, "AutoTargetBrightness"),
            **roi,
        }
        self.info.update(width=settings["width"], height=settings["height"])
        return settings

    # -- capture -----------------------------------------------------------
    def capture(self, *args, **kwargs) -> dict:
        with self.grab_lock:
            return self._capture(*args, **kwargs)

    def snapshot(self, *args, **kwargs) -> dict:
        with self.grab_lock:
            return self._snapshot(*args, **kwargs)

    def _capture(self, cfg: BaslerConfig, writer: FrameWriter, frames_dir: Path,
                should_continue: Callable[[int], bool], on_frame: Callable[[dict], None],
                frame_done: Callable[[], None]) -> dict:
        """Grab frames until should_continue(n) is False. Returns capture statistics."""
        from pypylon import pylon

        self.open(cfg)
        settings = self.apply(cfg)
        cam = self.cam
        pf = settings["pixel_format"] or ""
        self.last_pixel_format = pf
        writer.ensure_threads(cfg.writer_threads)
        timeout_ms = int(max(1000, 3 * 1000 / cfg.fps + (settings["exposure_us"] or 0) / 1000))
        n = skipped = timeouts = 0
        last_block = None
        self.status = "capturing"
        cam.StartGrabbing(pylon.GrabStrategy_OneByOne)
        try:
            for _ in range(cfg.warmup_frames):  # let auto exposure/white balance settle; frames discarded
                res = cam.RetrieveResult(timeout_ms, pylon.TimeoutHandling_Return)
                if res is not None and res.IsValid():
                    res.Release()
            while should_continue(n):
                res = cam.RetrieveResult(timeout_ms, pylon.TimeoutHandling_Return)
                if res is None or not res.IsValid():
                    timeouts += 1
                    if timeouts > 3:
                        raise RuntimeError("Basler grab timed out repeatedly")
                    continue
                try:
                    if not res.GrabSucceeded():
                        skipped += 1
                        log.warning("grab failed: %s", res.GetErrorDescription())
                        continue
                    block = res.BlockID
                    if last_block is not None and block > last_block + 1:
                        skipped += block - last_block - 1
                    last_block = block
                    arr = res.GetArray().copy()
                    meta = {"index": n, "t_wall": time.time(), "t_mono": time.monotonic(),
                            "camera_ts_ns": res.TimeStamp, "block_id": block,
                            "file": f"{n:06d}.{'png' if cfg.save_format != 'jpg' else 'jpg'}"}
                finally:
                    res.Release()
                writer.submit(frames_dir / f"{n:06d}", arr, pf, cfg, frame_done)
                on_frame(meta)
                if n % 5 == 0:
                    self._update_preview(arr, pf)
                n += 1
        finally:
            cam.StopGrabbing()
            self.status = "ready"
        settings.update(frames=n, skipped=skipped, warmup_frames=cfg.warmup_frames,
                        exposure_us_end=_get(cam, "ExposureTime"), gain_db_end=_get(cam, "Gain"))
        return settings

    def _snapshot(self, cfg: BaslerConfig, frames: int = 15) -> dict:
        """Grab a short burst (auto exposure settles), keep the last frame as the preview."""
        from pypylon import pylon

        self.open(cfg)
        settings = self.apply(cfg)
        cam = self.cam
        pf = settings["pixel_format"] or ""
        timeout_ms = int(max(1000, 3 * 1000 / cfg.fps + (settings["exposure_us"] or 0) / 1000))
        last = None
        self.status = "snapshot"
        cam.StartGrabbingMax(frames, pylon.GrabStrategy_OneByOne)
        try:
            while cam.IsGrabbing():
                res = cam.RetrieveResult(timeout_ms, pylon.TimeoutHandling_Return)
                if res is None or not res.IsValid():
                    break
                try:
                    if res.GrabSucceeded():
                        last = res.GetArray().copy()
                finally:
                    res.Release()
        finally:
            if cam.IsGrabbing():
                cam.StopGrabbing()
            self.status = "ready"
        if last is None:
            raise RuntimeError("snapshot: no frame grabbed")
        self._update_preview(last, pf)
        settings.update(exposure_us=_get(cam, "ExposureTime"), gain_db=_get(cam, "Gain"))
        return settings

    def _update_preview(self, arr: np.ndarray, pf: str) -> None:
        if pf in _DEBAYER:
            arr = cv2.cvtColor(arr, _DEBAYER[pf])
        elif pf.startswith("RGB"):
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        h, w = arr.shape[:2]
        scale = 640 / max(w, 1)
        self.last_frame = cv2.resize(arr, (640, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
