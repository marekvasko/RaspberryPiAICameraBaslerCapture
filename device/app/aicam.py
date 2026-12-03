"""Raspberry Pi AI Camera (IMX500): runs the hand detector on-sensor and reports detections."""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .config import DetectorConfig

log = logging.getLogger(__name__)


@dataclass
class Detection:
    cls: int
    label: str
    score: float
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 normalised to the preview frame

    @property
    def area(self) -> float:
        return max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1])

    def as_dict(self) -> dict:
        return {"cls": self.cls, "label": self.label, "score": round(self.score, 4),
                "box": [round(v, 5) for v in self.box]}


@dataclass
class FrameResult:
    t_wall: float
    t_mono: float
    sensor_ts_ns: int | None
    detections: list[Detection] = field(default_factory=list)
    # False when this camera frame carried no (new) network output; detections are then carried over
    # from the last inference for display only and must not count towards trigger decisions.
    inference: bool = True


class AICamera:
    PREVIEW_SIZE = (640, 480)

    def __init__(self, cfg_getter: Callable[[], DetectorConfig],
                 on_result: Callable[[FrameResult], None]):
        self._cfg = cfg_getter
        self._on_result = on_result
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._frame_lock = threading.Lock()
        self.latest_frame: np.ndarray | None = None  # BGR (picamera2 "RGB888")
        self.latest_result: FrameResult | None = None
        self.status = "stopped"
        self.error: str | None = None
        self.fps = 0.0
        self.inference_fps = 0.0
        self.model_path: str | None = None

    # -- lifecycle -------------------------------------------------------
    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_forever, name="aicam", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)

    def restart(self) -> None:
        self.stop()
        self.start()

    def get_frame(self) -> tuple[np.ndarray | None, FrameResult | None]:
        with self._frame_lock:
            return self.latest_frame, self.latest_result

    # -- main loop -------------------------------------------------------
    def _run_forever(self) -> None:
        while not self._stop.is_set():
            try:
                self._run()
            except Exception as e:
                log.exception("AI camera failed")
                self.status, self.error = "error", str(e)
                self._stop.wait(5)
        self.status = "stopped"

    def _run(self) -> None:
        from picamera2 import Picamera2
        from picamera2.devices import IMX500

        cfg = self._cfg()
        self.status, self.error, self.model_path = "loading model", None, cfg.model_path
        log.info("loading IMX500 network %s (first load of a new model can take ~1 min)", cfg.model_path)
        imx500 = IMX500(cfg.model_path)
        picam2 = Picamera2(imx500.camera_num)
        config = picam2.create_preview_configuration(
            main={"size": self.PREVIEW_SIZE, "format": "RGB888"},
            controls={"FrameRate": cfg.frame_rate},
            buffer_count=12,
        )
        picam2.start(config)
        input_w, input_h = imx500.get_input_size()
        pw, ph = self.PREVIEW_SIZE
        self.status = "running"
        log.info("AI camera running, network input %dx%d", input_w, input_h)
        n, n_inf, t0 = 0, 0, time.monotonic()
        try:
            while not self._stop.is_set():
                request = picam2.capture_request()
                try:
                    md = request.get_metadata()
                    frame = request.make_array("main")
                    t_wall, t_mono = time.time(), time.monotonic()
                    outputs = imx500.get_outputs(md, add_batch=True)
                    dets: list[Detection] = []
                    if outputs is not None:
                        cfg = self._cfg()
                        boxes, scores, classes = outputs[0][0], outputs[1][0], outputs[2][0]
                        for b, s, c in zip(boxes, scores, classes):
                            s = float(s)
                            if s < 0.05:
                                continue
                            # Ultralytics IMX export: boxes are x0,y0,x1,y1 in network-input pixels.
                            # convert_inference_coords wants normalised y0,x0,y1,x1 and returns x,y,w,h.
                            yx = (b[1] / input_h, b[0] / input_w, b[3] / input_h, b[2] / input_w)
                            x, y, w, h = imx500.convert_inference_coords(yx, md, picam2)
                            ci = int(c)
                            label = cfg.labels[ci] if ci < len(cfg.labels) else str(ci)
                            dets.append(Detection(ci, label, s, (x / pw, y / ph, (x + w) / pw, (y + h) / ph)))
                    if outputs is None:
                        prev = self.latest_result
                        res = FrameResult(t_wall, t_mono, md.get("SensorTimestamp"),
                                          prev.detections if prev else [], inference=False)
                    else:
                        res = FrameResult(t_wall, t_mono, md.get("SensorTimestamp"), dets)
                        n_inf += 1
                finally:
                    request.release()
                with self._frame_lock:
                    self.latest_frame, self.latest_result = frame, res
                self._on_result(res)
                n += 1
                if (dt := time.monotonic() - t0) >= 2.0:
                    self.fps, self.inference_fps = n / dt, n_inf / dt
                    n, n_inf, t0 = 0, 0, time.monotonic()
        finally:
            picam2.stop()
            picam2.close()
