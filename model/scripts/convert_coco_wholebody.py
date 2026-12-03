"""Convert COCO-WholeBody annotations into a YOLO detection dataset.

Classes: 0 face_box, 1 lefthand_box, 2 righthand_box (only *_valid boxes are kept).
Images are the regular COCO 2017 train/val images; annotations are coco_wholebody_{train,val}_v1.0.json
from https://github.com/jin-s13/COCO-WholeBody.

    uv run scripts/convert_coco_wholebody.py coco_wholebody_val_v1.0.json dataset/labels/val2017
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

CLASSES = {"face": 0, "lefthand": 1, "righthand": 2}


def main(ann_json: str, out_dir: str) -> None:
    data = json.load(open(ann_json))
    images = {im["id"]: im for im in data["images"]}
    per_image = defaultdict(list)
    for ann in data["annotations"]:
        for part, cls in CLASSES.items():
            if ann.get(f"{part}_valid"):
                per_image[ann["image_id"]].append((cls, ann[f"{part}_box"]))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for image_id, boxes in per_image.items():
        im = images[image_id]
        w, h = im["width"], im["height"]
        lines = [
            f"{c} {(x + bw / 2) / w} {(y + bh / 2) / h} {bw / w} {bh / h}" for c, (x, y, bw, bh) in boxes
        ]
        (out / im["file_name"].replace(".jpg", ".txt")).write_text("\n".join(lines) + "\n")
    print(f"wrote {len(per_image)} label files to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
