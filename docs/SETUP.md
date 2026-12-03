# Setup guide

This guide goes from blank hardware to a running capture device that uploads to your own server. It takes about an
hour, most of it waiting on downloads and builds.

- [1. Hardware](#1-hardware)
- [2. Raspberry Pi OS](#2-raspberry-pi-os)
- [3. Rootless Docker on the Pi](#3-rootless-docker-on-the-pi)
- [4. Host setup: firmware, udev, USB](#4-host-setup-firmware-udev-usb)
- [5. Deploy the device app](#5-deploy-the-device-app)
- [6. Deploy the ingest server](#6-deploy-the-ingest-server)
- [7. Connect device → server](#7-connect-device--server)
- [8. Tune it](#8-tune-it)
- [9. Rebuild the model (optional)](#9-rebuild-the-model-optional)
- [10. Adding more devices](#10-adding-more-devices)
- [Troubleshooting](#troubleshooting)

---

## 1. Hardware

| Part | Tested with | Notes |
|---|---|---|
| Raspberry Pi | Pi 5, 8 GB | 4 GB should work; the Pi 5's USB3 ports are needed for the Basler |
| AI camera | Raspberry Pi AI Camera (Sony IMX500) | connect to a CSI port (CAM/DISP 0 or 1) |
| Machine-vision camera | Basler dart **daA2448-70uc** (USB3 Vision, 5 MP colour) | any pylon USB3 camera should work |
| Storage | 64 GB microSD | an SSD/NVMe HAT is faster and lasts longer (see `storage.root`) |
| Power | official 27 W USB-C PSU | the Basler draws bus power, so a weak PSU causes USB drops |

Mount both cameras rigidly, **pointing at the same area and both upright**. The detector was trained on upright
images, and the IMX500 cannot rotate its input by 90°. A hand turned sideways scores noticeably lower.

## 2. Raspberry Pi OS

1. Flash **Raspberry Pi OS (64-bit), Debian 13 "trixie"** (Lite is fine) with Raspberry Pi Imager. In the Imager
   settings, set a hostname (e.g. `picapture01`), your user, and SSH with your public key.
2. Boot, SSH in, and update:
   ```sh
   sudo apt update && sudo apt full-upgrade -y && sudo reboot
   ```
3. Optional but recommended: install [Tailscale](https://tailscale.com/download/linux). The web UI has no login, so
   keep it on a private network.
   ```sh
   curl -fsSL https://tailscale.com/install.sh | sh && sudo tailscale up
   ```
4. Check that the AI camera is detected:
   ```sh
   rpicam-hello --list-cameras -t 1     # should list "imx500"
   lsusb | grep -i basler               # should list "Basler AG"
   ```

## 3. Rootless Docker on the Pi

The app runs in a **rootless** Docker container: the daemon runs as your user, not root.

```sh
# Docker CE from Docker's apt repository (includes the rootless extras)
curl -fsSL https://get.docker.com | sh
sudo apt install -y uidmap

# disable the root daemon, install the per-user daemon
sudo systemctl disable --now docker.service docker.socket
dockerd-rootless-setuptool.sh install
echo 'export DOCKER_HOST=unix:///run/user/$(id -u)/docker.sock' >> ~/.profile
export DOCKER_HOST=unix:///run/user/$(id -u)/docker.sock

# keep your user's services (the rootless daemon) running without a login session, and start them at boot
sudo loginctl enable-linger "$USER"
systemctl --user enable docker

docker run --rm hello-world
```

## 4. Host setup: firmware, udev, USB

Copy the `device/` folder from this repository to the Pi, e.g. into `~/picapture`:

```sh
# on your computer, in this repository
rsync -a device/ <user>@<pi-host>:picapture/
```

Then on the Pi:

```sh
sudo ~/picapture/host/setup-host.sh
```

The script is idempotent. It:

- installs `imx500-all` (IMX500 sensor firmware and example networks) and `imx500-tools` (the `imx500-package` packager)
- installs `host/99-picapture-cameras.rules`. Rootless Docker drops your user's supplementary groups such as
  `video`, so the container can't open `/dev/dma_heap/*`, `/dev/media*`, `/dev/video*` or the Basler USB device
  through group membership. This rule makes those device classes accessible without it. That's appropriate for a
  single-purpose capture device; don't use it on a shared multi-user machine.
- raises the usbfs buffer to 1000 MB (`host/usbfs-basler.conf`). Basler recommends this for USB3 cameras; the
  default is 16 MB.
- enables linger for your user.

Unplug and replug the Basler once, or reboot, so the new USB permissions apply.

## 5. Deploy the device app

```sh
cd ~/picapture
mkdir -p models config data
cp .env.example .env                         # set UI_BIND (e.g. the Pi's Tailscale IP from `tailscale ip -4`)
cp config.example.yaml config/config.yaml    # edited in step 7
```

**Model.** The packaged hand detector is in this repository at
`model/weights/yolo11n_cocowholebody_hands_640_imx_model/network.rpk`. Copy it to the Pi:

```sh
# on your computer
scp model/weights/yolo11n_cocowholebody_hands_640_imx_model/network.rpk <user>@<pi-host>:picapture/models/
```

**Build and start**. The first build takes about 5–10 minutes on a Pi 5.

```sh
docker compose up -d --build
docker logs -f picapture
```

Expect `AI camera running, network input 640x640` and `Basler connected: {...}`. The first load of a new network
onto the IMX500 can take about a minute.

Open `http://<pi-host>:8080`. You should see the live AI-camera view with face and hand boxes.
Click **Trigger now** to record a test session. It's stored under `~/picapture/data/sessions/`.

The container restarts automatically (`restart: unless-stopped`) and comes back after a reboot, because the rootless
daemon is enabled and lingering.

Upload is not configured yet, so the status page shows upload errors until step 7.

## 6. Deploy the ingest server

The server receives sessions over HTTPS and has a password-protected session browser. It runs on any Docker host
with a public hostname, or one reachable only on your tailnet (see the note below). Pick one option.

### Option A — standalone with Caddy (no existing reverse proxy)

Requirements: ports 80 and 443 reachable from the internet, and a DNS name (e.g. `ingest.example.com`) pointing at
the machine. Caddy obtains a Let's Encrypt certificate automatically.

```sh
cd server
cp .env.example .env
python3 -c 'import secrets;print(secrets.token_urlsafe(32))'                       # -> device token
docker run --rm caddy:2 caddy hash-password --plaintext 'choose-a-password'       # -> UI password hash
```

Edit `.env`:

```sh
INGEST_HOST=ingest.example.com
INGEST_TOKENS=picapture01:<device token>
DATA_DIR=./data
UI_USER=admin
UI_PASSWORD_HASH=$$2a$$14$$...        # the hash, with every "$" written as "$$"
```

```sh
docker compose -f compose.standalone.yaml up -d --build
curl https://ingest.example.com/healthz          # {"ok":true,...}
```

### Option B — behind an existing Traefik

`compose.yaml` assumes all of the following:

- Traefik's docker provider
- an external Docker network named `web`
- an entrypoint named `websecure`
- a cert resolver named `tlschallenge`

Set `INGEST_HOST`, `INGEST_TOKENS`, `DATA_DIR`, and `UI_AUTH_MIDDLEWARE` (an existing basic-auth middleware, e.g.
`my-auth@file`) in `.env`, then run:

```sh
docker compose up -d --build
```

The labels create two routers. `/api/v1/*` and `/healthz` go straight to the app, which checks the bearer token.
Everything else goes through the basic-auth middleware.

> **Tailnet only, no public DNS:** you can skip HTTPS entirely. Run `ingest` with a port published
> (`ports: ["8000:8000"]`) and set the device's `upload.url` to `http://<server-tailscale-name>:8000`. Tailscale
> already encrypts the traffic. The session browser is then reachable by anyone on your tailnet.

The session browser is at `https://<INGEST_HOST>/`. It shows one card per session; click a card for detections,
the score timeline, all frames, and the configuration used.

## 7. Connect device → server

On the Pi, edit `~/picapture/config/config.yaml`. Or use the **Full configuration (YAML)** editor in the web UI;
the token shows as `***` there and is preserved if left unchanged.

```yaml
device_id: picapture01               # must match the name the token is bound to on the server
upload:
  enabled: true
  url: https://ingest.example.com
  token: <device token>
```

The app picks up changes within 2 s, with no restart needed. Click **Trigger now**. Within a few seconds the
status page should show `Last upload … Mbit/s`, and the session should appear in the server's browser.

Uploads happen file by file, each verified by SHA-256, and are committed atomically on the server. An interrupted
upload resumes where it stopped and retries every `retry_interval_s` while the server is unreachable. Sessions stay
on the Pi until they are uploaded. After that they are deleted after `keep_uploaded_days`, or immediately if
`delete_after_upload` is set.

## 8. Tune it

Everything is in the web UI (`http://<pi-host>:8080`) and in `config/config.yaml`.

| Goal | Setting |
|---|---|
| Trigger on fainter/smaller hands | lower `detector.confidence` (0.3 is a good start), lower `min_box_area` |
| Fewer false triggers | raise `confidence` / `consecutive_frames` |
| Record a fixed burst vs. as long as a hand is visible | `trigger.mode: burst` with `burst_frames`, or `while_present` with `release_frames` |
| Longer / shorter capture | `basler.fps`, `trigger.burst_frames`, `trigger.max_duration_s`, `cooldown_s` |
| Sharp images of moving hands | fixed `exposure_us` (e.g. 2000–5000) with enough light, or cap `auto_exposure_max_us` |
| Expose for the hand, not the background | **Basler auto-exposure ROI** card: take a snapshot, drag a box over the hand area, save |
| Lossless output | `basler.save_format: png`, or `raw` (undebayered Bayer PNG; smallest lossless) |
| Pause capturing | `trigger.enabled: false` (*Trigger now* still works) |

Throughput reference (Pi 5, daA2448-70uc 2448×2048):

| Measure | Value |
|---|---|
| IMX500 detector | ~7.5 inferences/s |
| JPEG output | ~2.3 MB/frame at quality 95 |
| microSD write speed | ~34 MB/s, so ≤ ~12 fps of JPEG sustained, more in short bursts thanks to the RAM queue |
| Upload | 100–170 Mbit/s observed |

## 9. Rebuild the model (optional)

You only need this to retrain or change the detector. The included `network.rpk` is ready to use.
Run these steps on an x86-64 Linux machine with an NVIDIA GPU and **plenty of RAM: MCT quantization peaked at about
90 GB**.

1. **Dataset:** download the COCO 2017 train/val images and the COCO-WholeBody annotations
   (`coco_wholebody_{train,val}_v1.0.json`, from https://github.com/jin-s13/COCO-WholeBody). Then convert:
   ```sh
   cd model && uv sync
   uv run scripts/convert_coco_wholebody.py coco_wholebody_train_v1.0.json ../datasets/coco_wholebody/labels/train2017
   uv run scripts/convert_coco_wholebody.py coco_wholebody_val_v1.0.json   ../datasets/coco_wholebody/labels/val2017
   # put the images in ../datasets/coco_wholebody/images/{train2017,val2017}
   ```
2. **Train:** the included weights are YOLO11n, 400 epochs at 640 px, mAP50 0.567.
   ```sh
   uv run scripts/train.py --data coco_wholebody.yaml --epochs 400
   ```
3. **Export to IMX500:** this runs MCT INT8 quantization calibrated on WholeBody val, adds on-chip NMS, then runs
   Sony's converter, producing `packerOut.zip`.
   ```sh
   uv run scripts/export_imx.py runs/detect/hands/weights/best.pt --fraction 0.2
   ```
   If the converter step is interrupted, rerun only that step:
   `.venv/bin/imxconv-pt -i <out>/model_imx.onnx -o <out> --no-input-persistency`.
4. **Package on the Pi** (`imx500-tools`):
   ```sh
   imx500-package -i packerOut.zip -o pkg && cp pkg/network.rpk ~/picapture/models/network.rpk
   docker restart picapture
   ```

The network outputs are boxes (x0,y0,x1,y1 in 640-px input coordinates), scores, classes and a count. Classes are
`0 face, 1 left hand, 2 right hand`. If you change the classes, update `detector.labels` / `trigger_labels`.

## 10. Adding more devices

For each new Pi:

1. Repeat steps 2–5.
2. Give it a unique `device_id`.
3. On the server, add a token to `INGEST_TOKENS` (comma-separated, `name:token`) and run `docker compose up -d`
   (or `docker compose -f compose.standalone.yaml up -d` for option A).

Sessions are stored per device under `DATA_DIR/<device_id>/<YYYY-MM-DD>/`, and the browser can filter by device.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `PermissionError: /dev/dma_heap/...` or `/dev/media*` | the udev rule isn't active: rerun `setup-host.sh` and check `ls -l /dev/dma_heap/` shows `crw-rw-rw-` |
| `no Basler camera found` / USB open denied | replug the camera after `setup-host.sh`; check `ls -l /dev/bus/usb/*/*` and that it's on a blue USB3 port |
| Basler drops frames (`skipped` > 0) | check `cat /sys/module/usbcore/parameters/usbfs_memory_mb` is 1000, use the official PSU, lower `fps` |
| apt `OpenPGP signature verification failed` while building | the image uses the Raspberry Pi keyring shipped in `device/` (`raspberrypi-archive-keyring.pgp`). If it ever goes stale, copy `/usr/share/keyrings/raspberrypi-archive-keyring.pgp` from an up-to-date Pi OS. |
| AI camera `loading model` for a long time | the first upload of a network to the sensor takes about a minute; later starts are fast |
| No detections / low scores | make sure the camera is upright and the scene is lit; lower `detector.confidence` |
| Black or dark Basler frames | fixed `exposure_us` too short: use auto (`null`), raise `auto_exposure_max_us`/`gain`, or add light |
| Uploads `HTTP 401/403` | token wrong, or `device_id` doesn't match the name the token is bound to in `INGEST_TOKENS` |
| UI not reachable | `UI_BIND` must be an address the Pi has (`tailscale ip -4`); `0.0.0.0` binds all interfaces |
