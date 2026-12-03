# Capture device image for Raspberry Pi 5 (arm64), Debian trixie.
# libcamera / picamera2 come from the Raspberry Pi apt repo so they match the host kernel drivers.
FROM debian:trixie-slim

ARG DEBIAN_FRONTEND=noninteractive
# Current Raspberry Pi archive keyring (copied from Raspberry Pi OS; the .gpg.key on the web is SHA1-bound
# and rejected by trixie's sqv).
COPY raspberrypi-archive-keyring.pgp /usr/share/keyrings/raspberrypi-archive-keyring.pgp
RUN echo "deb [signed-by=/usr/share/keyrings/raspberrypi-archive-keyring.pgp] http://archive.raspberrypi.com/debian/ trixie main" \
    > /etc/apt/sources.list.d/raspi.list \
 && apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    python3 python3-venv python3-pip python3-picamera2 python3-numpy \
    python3-fastapi python3-uvicorn python3-httpx python3-yaml python3-pydantic \
    libgl1 libglib2.0-0t64 \
 && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv --system-site-packages /venv \
 && /venv/bin/pip install --no-cache-dir "pypylon>=4" "opencv-python-headless>=4.10"
ENV PATH=/venv/bin:$PATH PYTHONUNBUFFERED=1
# picamera2's IMX500 helper probes debugfs, then `sudo -n ...`, for a firmware-upload progress bar and only
# handles a *failing* sudo, not a missing one. A stub that fails makes it fall back to "no progress bar".
RUN printf '#!/bin/sh\nexit 1\n' > /usr/local/bin/sudo && chmod +x /usr/local/bin/sudo

WORKDIR /srv
COPY app /srv/app
EXPOSE 8080
CMD ["python", "-m", "app.main"]
