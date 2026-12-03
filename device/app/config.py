"""Device configuration: a single YAML file, validated with pydantic, hot-reloadable."""
from __future__ import annotations

import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Callable, Literal

import yaml
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)


class DetectorConfig(BaseModel):
    model_path: str = "/models/network.rpk"
    labels: list[str] = ["face", "left_hand", "right_hand"]
    trigger_labels: list[str] = ["left_hand", "right_hand"]
    # Sensitivity: minimum detection score for a hand to count.
    confidence: float = Field(0.5, ge=0.0, le=1.0)
    # Minimum box area as a fraction of the AI-camera frame (filters far-away / tiny hands).
    min_box_area: float = Field(0.002, ge=0.0, le=1.0)
    # Hand must be seen in this many consecutive inference frames before a session starts.
    consecutive_frames: int = Field(3, ge=1, le=300)
    # In "while_present" mode the session ends after this many consecutive frames without a hand.
    release_frames: int = Field(15, ge=1, le=3000)
    frame_rate: float = Field(30.0, gt=0, le=30.0)
    preview_fps: float = Field(8.0, gt=0, le=30.0)


class TriggerConfig(BaseModel):
    enabled: bool = True
    # burst: capture a fixed number of frames; while_present: keep capturing while a hand is visible.
    mode: Literal["burst", "while_present"] = "burst"
    burst_frames: int = Field(30, ge=1, le=100000)
    max_duration_s: float = Field(10.0, gt=0, le=3600)
    cooldown_s: float = Field(2.0, ge=0, le=3600)


class AutoRoiConfig(BaseModel):
    """Region the Basler auto functions (exposure/gain, white balance) measure, normalised to the image."""
    enabled: bool = False
    x: float = Field(0.25, ge=0.0, lt=1.0)
    y: float = Field(0.25, ge=0.0, lt=1.0)
    w: float = Field(0.5, gt=0.0, le=1.0)
    h: float = Field(0.5, gt=0.0, le=1.0)
    use_for_brightness: bool = True  # auto exposure + auto gain
    use_for_white_balance: bool = True


class BaslerConfig(BaseModel):
    serial: str | None = None  # None = first camera found
    fps: float = Field(10.0, gt=0, le=1000)
    exposure_us: float | None = Field(4000.0, gt=0)  # None = auto exposure
    gain_db: float | None = Field(0.0, ge=0)  # None = auto gain
    pixel_format: str | None = None  # e.g. BayerRG8, Mono8; None = camera default
    white_balance_auto: bool = True
    auto_roi: AutoRoiConfig = AutoRoiConfig()
    # Auto exposure/gain behaviour (only used when exposure_us / gain_db are null).
    auto_target_brightness: float = Field(0.5, ge=0.0, le=1.0)
    auto_exposure_max_us: float = Field(20000.0, gt=0)  # cap to limit motion blur of moving hands
    auto_gain_max_db: float = Field(24.0, ge=0)
    auto_profile: Literal["MinimizeGain", "MinimizeExposureTime"] = "MinimizeGain"
    # Frames grabbed and discarded at session start so auto exposure can settle (0 = none).
    warmup_frames: int = Field(0, ge=0, le=300)
    # raw: sensor data as single-channel PNG (lossless, debayer offline)
    # png / jpg: debayered colour image
    save_format: Literal["raw", "png", "jpg"] = "jpg"
    jpeg_quality: int = Field(95, ge=1, le=100)
    png_compression: int = Field(1, ge=0, le=9)
    writer_threads: int = Field(3, ge=1, le=8)


class StorageConfig(BaseModel):
    root: str = "/data/sessions"
    min_free_gb: float = Field(5.0, ge=0)
    delete_after_upload: bool = False
    # Uploaded sessions older than this are deleted (0 = keep forever).
    keep_uploaded_days: float = Field(7.0, ge=0)
    save_aicam_snapshot: bool = True


class UploadConfig(BaseModel):
    enabled: bool = True
    url: str = ""  # e.g. https://ingest.example.com ; empty = no upload
    token: str = ""
    retry_interval_s: float = Field(30.0, ge=1)
    timeout_s: float = Field(600.0, ge=10)
    verify_tls: bool = True


class Config(BaseModel):
    device_id: str = "picapture01"
    detector: DetectorConfig = DetectorConfig()
    trigger: TriggerConfig = TriggerConfig()
    basler: BaslerConfig = BaslerConfig()
    storage: StorageConfig = StorageConfig()
    upload: UploadConfig = UploadConfig()


class ConfigStore:
    """Holds the current config; persists edits and notices edits made to the file on disk."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._listeners: list[Callable[[Config, Config], None]] = []
        self._mtime = 0.0
        if self.path.exists():
            self.config = self._load()
        else:
            self.config = Config()
            self._write(self.config)

    def _load(self) -> Config:
        self._mtime = self.path.stat().st_mtime
        return Config.model_validate(yaml.safe_load(self.path.read_text()) or {})

    def _write(self, cfg: Config) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".config")
        with os.fdopen(fd, "w") as f:
            yaml.safe_dump(cfg.model_dump(), f, sort_keys=False)
        os.replace(tmp, self.path)
        self._mtime = self.path.stat().st_mtime

    def on_change(self, fn: Callable[[Config, Config], None]) -> None:
        self._listeners.append(fn)

    def update(self, data: dict) -> Config:
        new = Config.model_validate(data)
        with self._lock:
            old, self.config = self.config, new
            self._write(new)
        self._notify(old, new)
        return new

    def poll_file(self) -> None:
        """Reload if the YAML file was edited externally."""
        try:
            mtime = self.path.stat().st_mtime
        except FileNotFoundError:
            return
        if mtime == self._mtime:
            return
        try:
            new = self._load()
        except Exception as e:  # keep running on a broken edit
            log.error("ignoring invalid config file edit: %s", e)
            self._mtime = mtime
            return
        with self._lock:
            old, self.config = self.config, new
        log.info("config reloaded from disk")
        self._notify(old, new)

    def _notify(self, old: Config, new: Config) -> None:
        for fn in self._listeners:
            try:
                fn(old, new)
            except Exception:
                log.exception("config listener failed")
