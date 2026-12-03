"""Train the face/left-hand/right-hand detector (reproduces run `train3`, YOLO11n, 400 epochs @ 640).

    uv run scripts/train.py --data /path/to/coco_wholebody.yaml
"""
import argparse

from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--data", default=str(__import__("pathlib").Path(__file__).resolve().parent.parent / "coco_wholebody.yaml"))
p.add_argument("--model", default="yolo11n.pt")
p.add_argument("--epochs", type=int, default=400)
p.add_argument("--imgsz", type=int, default=640)
a = p.parse_args()
YOLO(a.model).train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=-1, name="hands")
