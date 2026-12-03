#!/bin/sh
# One-time host setup for the Pi (run with sudo). Idempotent.
set -eu
apt-get update
apt-get install -y imx500-all imx500-tools     # IMX500 sensor firmware + imx500-package (rpk packager)
install -m 644 "$(dirname "$0")/99-picapture-cameras.rules" /etc/udev/rules.d/
rm -f /etc/udev/rules.d/69-basler-cameras.rules
install -m 644 "$(dirname "$0")/usbfs-basler.conf" /etc/tmpfiles.d/
systemd-tmpfiles --create /etc/tmpfiles.d/usbfs-basler.conf
udevadm control --reload
udevadm trigger --subsystem-match=dma_heap --subsystem-match=media --subsystem-match=video4linux --subsystem-match=usb
loginctl enable-linger "${SUDO_USER:-$USER}"   # rootless docker keeps running without a login
echo "host setup done"
