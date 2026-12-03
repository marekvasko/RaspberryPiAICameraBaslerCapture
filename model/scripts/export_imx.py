"""Export a trained Ultralytics detector to the IMX500 (Raspberry Pi AI Camera) format.

Runs Sony MCT post-training quantization (calibrated on COCO-WholeBody val images), then the
imx500-converter, producing <name>_imx_model/ with packerOut.zip + labels.txt.
The final network.rpk is produced on the Pi with `imx500-package` (see ../README.md).

    uv run scripts/export_imx.py weights/yolo11n_cocowholebody_hands_640.pt
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent.parent
p = argparse.ArgumentParser()
p.add_argument("weights")
p.add_argument("--data", default=str(HERE / "calib.yaml"))
p.add_argument("--imgsz", type=int, default=640)
p.add_argument("--fraction", type=float, default=1.0, help="fraction of calibration images to use")
a = p.parse_args()

out = YOLO(a.weights).export(format="imx", imgsz=a.imgsz, data=a.data, fraction=a.fraction, int8=True)
print("exported:", out)
