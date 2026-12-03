# Raspberry Pi AI Camera → Basler capture

A Raspberry Pi 5 runs a hand detector **on the sensor of the Raspberry Pi AI Camera (Sony IMX500)**. When a hand
appears, the Pi records a burst from a **Basler USB3 machine-vision camera**. It stores the burst locally as one
*session*, then uploads it over HTTPS to an ingest server that has a browsable session archive.

**→ Step-by-step installation on a new device: [docs/SETUP.md](docs/SETUP.md)**

```
IMX500: YOLO11n face/hand detector, ~7.5 inferences/s, on-sensor
        │ detections
        ▼
trigger state machine ──▶ Basler burst @ N fps ──▶ writer pool (jpg / png / raw)
                                                        │
                                                        ▼
                               data/sessions/<device>_<UTC time>/
                                                        │ uploader: per-file, SHA-256, resumable
                                                        ▼
                     https://<ingest host>  →  data/<device>/<YYYY-MM-DD>/<session>/  +  session browser
```

| Folder | Runs on | What |
|---|---|---|
| [`device/`](device) | Raspberry Pi | rootless Docker app: AI camera, trigger, Basler capture, local storage, uploader, web UI |
| [`server/`](server) | any Docker host | ingest API, plus a password-protected session browser (Caddy or Traefik) |
| [`model/`](model) | GPU workstation | weights, dataset conversion, training and IMX500 export scripts, and the ready-made `network.rpk` |
| [`docs/`](docs) | — | setup guide |

## Features

- **On-sensor detection:** the detector runs entirely on the IMX500, so the Pi's CPU is free for capture. Classes are
  face, left hand and right hand. Sensitivity, minimum hand size and the number of consecutive frames needed to
  trigger are all configurable.
- **Two trigger modes:** `burst` records a fixed number of frames. `while_present` records until the hand has been
  gone for N inferences. Both have a hard duration cap and a cooldown.
- **Basler capture:**
  - configurable fps, fixed or auto exposure and gain, and auto white balance
  - an **auto-exposure ROI** you draw on a snapshot, so the camera exposes for the hand rather than the background
  - auto limits (max exposure against motion blur, max gain, target brightness) and warm-up frames
- **Sessions:** frames plus per-frame timestamps, every AI-camera inference during the session, the trigger frame,
  and the full configuration and Basler settings actually used.
- **Reliable upload:** per-file SHA-256 checks, atomic commit on the server, resume after interruption, retries
  while offline, per-device tokens, and retention on the device.
- **Device web UI:** live AI-camera stream with boxes, last Basler frame, status (inference fps, writer queue, disk,
  upload queue), a settings form, a full YAML editor, manual trigger, and the session list.
- **Session browser on the server:**
  - session cards with thumbnails, filterable by device and day
  - per session: the trigger frame with boxes, a detection-score timeline aligned with the Basler frames, the frame
    gallery, and the configuration at capture time
- **Model pipeline:** COCO-WholeBody to YOLO labels, training, Sony MCT INT8 quantization, the IMX500 converter, and
  `imx500-package`.

## Hardware tested

| Part | Model |
|---|---|
| Computer | Raspberry Pi 5 (8 GB), Raspberry Pi OS 13 "trixie" 64-bit |
| AI camera | Raspberry Pi AI Camera (IMX500) |
| Capture camera | Basler dart daA2448-70uc (2448×2048, USB3 Vision) |

## Quick reference

### Device configuration ([`device/config.example.yaml`](device/config.example.yaml))

| Key | Meaning |
|---|---|
| `device_id` | unique name; uploads are stored under it, and the server token is bound to it |
| `detector.confidence` | sensitivity: minimum hand score (0.3 is a good start) |
| `detector.min_box_area` | ignore tiny or far-away hands (fraction of the frame area) |
| `detector.consecutive_frames` | inferences with a hand needed before a session starts |
| `trigger.mode` | `burst` (`burst_frames`) or `while_present` (`release_frames`) |
| `trigger.max_duration_s`, `cooldown_s` | hard cap per session, and the pause between sessions |
| `basler.fps`, `exposure_us`, `gain_db` | capture rate; `null` exposure/gain = auto |
| `basler.auto_roi`, `auto_*`, `warmup_frames` | auto-exposure measuring region and limits |
| `basler.save_format` | `jpg` (~2.3 MB/frame), `png`, or `raw` (undebayered Bayer PNG) |
| `storage.*` | session root, minimum free disk, delete after upload, retention |
| `upload.url`, `upload.token`, `upload.enabled` | the ingest server (the token is redacted in the UI/API) |

Changes made in the web UI or directly in the file apply within 2 seconds, without a restart.

### Session layout

```
<device>_<YYYYmmddTHHMMSS>_<ms>/
  frames/000000.jpg …     Basler frames
  frames.jsonl            per frame: wall/monotonic time, camera timestamp, block id
  detections.jsonl        every AI-camera inference during the session (boxes normalised 0..1)
  aicam_trigger.jpg       AI-camera frame at the trigger moment
  session.json            timing, frame count, skipped frames, Basler settings used, config snapshot
```

### Ingest protocol

Every request authenticates with `Authorization: Bearer <token>` and `X-Device-Id`.

1. `PUT /api/v1/sessions/{sid}/files/{path}`: upload one file, with an `X-Sha256` header.
2. `POST /api/v1/sessions/{sid}/commit`: send `{"device_id", "files": {path: sha256}}`. The server verifies every
   hash, then moves the session from `.incoming/` into the archive in one step.

Each request is small, so reverse-proxy timeouts don't matter.

### Model

`model/weights/yolo11n_cocowholebody_hands_640.pt`:

- YOLO11n trained on COCO-WholeBody boxes (face, left hand, right hand) for 400 epochs at 640 px
- val mAP50 0.567, mAP50-95 0.392
- exported to `model/weights/yolo11n_cocowholebody_hands_640_imx_model/network.rpk`, which uses 90% of the IMX500's
  8 MB of memory

A YOLOv8n variant of the same recipe is included too (mAP50 0.572). See [docs/SETUP.md §9](docs/SETUP.md#9-rebuild-the-model-optional)
to retrain or re-export.

## Limitations / ideas

- **Mount both cameras upright and aimed at the same area.** The detector was trained on upright images, and the
  IMX500 can't rotate its input by 90°.
- **No hand keypoints on the sensor yet.** Options:
  - train `yolo11n-pose` on COCO-WholeBody hand keypoints and export it the same way (Ultralytics' IMX export
    supports pose)
  - compute keypoints on the server from the Basler frames
- Sessions are written to the Pi's storage, which is microSD by default (~34 MB/s). Very high frame rates of
  JPEG/PNG need faster storage (NVMe) or a RAM disk as `storage.root`.
- While the writer encodes 5 MP JPEGs at 10 fps, the AI-camera preview drops to about 18 fps.

## License

The code in this repository is licensed under the [MIT License](LICENSE).

Third-party terms still apply to some parts:

- **Model weights** (`model/weights/`) were trained with [Ultralytics](https://github.com/ultralytics/ultralytics),
  which is **AGPL-3.0** (Ultralytics also sells an Enterprise license). Using or redistributing the weights, and
  running the `model/` scripts, which depend on Ultralytics, falls under Ultralytics' terms. The device and server
  apps don't use Ultralytics.
- **Training data:** COCO 2017 images plus [COCO-WholeBody](https://github.com/jin-s13/COCO-WholeBody)
  annotations. Check their terms before redistributing derived datasets.
