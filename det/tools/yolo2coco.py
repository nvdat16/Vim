#!/usr/bin/env python
"""
Convert a YOLO-format detection dataset into COCO json files.

Supported layouts (class names come from classes.txt, or `names` in a *.yaml):

    DATA_ROOT/classes.txt                    DATA_ROOT/classes.txt
    DATA_ROOT/train/images/xxx.jpg    or     DATA_ROOT/train/xxx.jpg
    DATA_ROOT/train/labels/xxx.txt           DATA_ROOT/train/xxx.txt
    DATA_ROOT/val/...                        DATA_ROOT/val/...
    DATA_ROOT/test/...  (optional)           DATA_ROOT/test/...

Each label line is `class x_center y_center width height` (normalized to 0-1).
Polygon lines (`class x1 y1 x2 y2 ...`) are converted to their bounding box.

Writes OUT_DIR/{train,val,test}.json with absolute image paths, so the
datasets can be registered with an empty image root.

Usage:
    python tools/yolo2coco.py --data-root /path/to/dataset --out-dir /path/to/coco
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image, ImageOps

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = {"train": ["train"], "val": ["val", "valid"], "test": ["test"]}


def read_class_names(root):
    txt = root / "classes.txt"
    if txt.exists():
        return [line.strip() for line in txt.read_text(encoding="utf-8").splitlines() if line.strip()]
    for path in sorted(root.glob("*.yaml")) + sorted(root.glob("*.yml")):
        names = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("names")
        if isinstance(names, dict):
            return [names[k] for k in sorted(names, key=int)]
        if isinstance(names, list):
            return names
    raise FileNotFoundError(f"No classes.txt or *.yaml with `names` in {root}")


def label_path(img_path):
    # .../images/xxx.jpg -> .../labels/xxx.txt ; otherwise xxx.txt next to the image
    parts = list(img_path.parts)
    if "images" in parts:
        i = len(parts) - 1 - parts[::-1].index("images")
        parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def convert_split(split_dir, class_names):
    images, annotations = [], []
    stats = Counter()

    for img_path in sorted(p for p in split_dir.rglob("*") if p.suffix.lower() in IMG_EXTS):
        # size after EXIF rotation, the same way detectron2 reads images
        with Image.open(img_path) as im:
            width, height = ImageOps.exif_transpose(im).size
        image_id = len(images) + 1
        images.append({"id": image_id, "file_name": str(img_path.resolve()),
                       "width": width, "height": height})

        lbl = label_path(img_path)
        if not lbl.exists():
            stats["images without label file"] += 1
            continue

        for line in lbl.read_text().splitlines():
            values = line.split()
            if not values:
                continue
            cls, coords = int(float(values[0])), [float(v) for v in values[1:]]
            if not 0 <= cls < len(class_names) or len(coords) < 4 or len(coords) % 2:
                stats["invalid lines skipped"] += 1
                continue

            if len(coords) == 4:  # x_center y_center w h
                xc, yc, w, h = coords
                x0, y0, x1, y1 = xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
            else:  # polygon -> bounding box
                xs, ys = coords[0::2], coords[1::2]
                x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)

            # to pixels, clipped to the image
            x0, x1 = max(0.0, x0 * width), min(float(width), x1 * width)
            y0, y1 = max(0.0, y0 * height), min(float(height), y1 * height)
            if x1 - x0 < 1 or y1 - y0 < 1:
                stats["tiny boxes skipped"] += 1
                continue

            annotations.append({
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": cls + 1,  # COCO category ids start at 1
                "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                "area": round((x1 - x0) * (y1 - y0), 2),
                "iscrowd": 0,
            })

    categories = [{"id": i + 1, "name": name} for i, name in enumerate(class_names)]
    return {"images": images, "annotations": annotations, "categories": categories}, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True, type=Path, help="YOLO dataset folder")
    parser.add_argument("--out-dir", required=True, type=Path, help="where to write {split}.json")
    args = parser.parse_args()

    class_names = read_class_names(args.data_root)
    print(f"{len(class_names)} classes: {class_names}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for split, folder_names in SPLITS.items():
        split_dir = next((args.data_root / f for f in folder_names if (args.data_root / f).is_dir()), None)
        if split_dir is None:
            print(f"[{split}] not found, skipped")
            continue
        coco, stats = convert_split(split_dir, class_names)
        (args.out_dir / f"{split}.json").write_text(json.dumps(coco))

        per_class = Counter(class_names[a["category_id"] - 1] for a in coco["annotations"])
        with_boxes = len({a["image_id"] for a in coco["annotations"]})
        print(f"[{split}] {len(coco['images'])} images ({with_boxes} with boxes), "
              f"{len(coco['annotations'])} boxes -> {args.out_dir / f'{split}.json'}")
        print(f"    boxes per class: {dict(per_class)}")
        if stats:
            print(f"    warnings: {dict(stats)}")


if __name__ == "__main__":
    main()
