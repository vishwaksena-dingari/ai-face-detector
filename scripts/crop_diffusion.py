#!/usr/bin/env python3
"""
Crop diffusion dataset images to face region and update split CSVs.

SFHQ diffusion images are portrait shots (head + upper body).
FFHQ real and TPDNE GAN images are already tight face crops.
Running this once removes the composition difference so the model
learns texture artifacts, not body framing.

Originals stay untouched in dataset/diffusion_raw/ as backup.
Cropped versions are written to dataset/diffusion/.
Split CSVs are updated in-place to point to the cropped folder.

Usage:
    python scripts/crop_diffusion.py
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DIFFUSION_DIR = Path("dataset/diffusion_raw")
CROPPED_DIR   = Path("dataset/diffusion")
SPLITS_DIR    = Path("splits")

_cascade = None


def _get_cascade():
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    return _cascade


def _face_crop(img_path: Path, out_size: int = 512) -> Image.Image:
    """
    Detect the largest face and crop to it with 50% padding on each side.
    Falls back to a center-horizontal, top-biased square when no face found.
    Saves at out_size x out_size (training pipeline resizes to 224 anyway).
    """
    pil_img = Image.open(img_path).convert("RGB")
    arr = np.array(pil_img)
    h, w = arr.shape[:2]

    gray  = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    faces = _get_cascade().detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30)
    )

    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        pad = int(max(fw, fh) * 0.5)
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(w, x + fw + pad), min(h, y + fh + pad)
        side   = max(x2 - x1, y2 - y1)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        x1     = max(0, cx - side // 2)
        y1     = max(0, cy - side // 2)
        x2     = min(w, x1 + side)
        y2     = min(h, y1 + side)
        arr    = arr[y1:y2, x1:x2]
    else:
        side = min(h, w)
        x1   = (w - side) // 2
        arr  = arr[:side, x1:x1 + side]

    return Image.fromarray(arr).resize((out_size, out_size), Image.LANCZOS)


def _update_csv(csv_path: Path):
    rows = []
    changed = 0
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if "dataset/diffusion_raw/" in row["path"]:
                row["path"] = row["path"].replace(
                    "dataset/diffusion_raw/", "dataset/diffusion/"
                )
                changed += 1
            rows.append(row)

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"  {csv_path.name}: updated {changed} paths")


def main():
    if not DIFFUSION_DIR.exists():
        print(f"Error: {DIFFUSION_DIR} not found. Run from project root.")
        sys.exit(1)

    CROPPED_DIR.mkdir(parents=True, exist_ok=True)

    imgs = sorted(DIFFUSION_DIR.glob("*.jpg")) + sorted(DIFFUSION_DIR.glob("*.png"))
    print(f"Cropping {len(imgs)} diffusion images to face region...")

    fallback = 0
    for img_path in imgs:
        out_path = CROPPED_DIR / img_path.name
        if out_path.exists():
            continue
        try:
            _face_crop(img_path).save(out_path, quality=95)
        except Exception as e:
            print(f"  warning: {img_path.name} failed ({e}), using fallback")
            Image.open(img_path).convert("RGB").save(out_path, quality=95)
            fallback += 1

    print(f"  Saved {len(imgs)} images to {CROPPED_DIR}/")
    if fallback:
        print(f"  {fallback} images used fallback crop (no face detected)")

    print("Updating split CSVs...")
    for split in ["train.csv", "val.csv", "test.csv"]:
        _update_csv(SPLITS_DIR / split)

    print("Done. Originals untouched in dataset/diffusion_raw/")


if __name__ == "__main__":
    main()
