#!/usr/bin/env python3
"""
Move approved staged images into the main dataset and update splits.

Run this after you have reviewed the staged folders and deleted bad images.
It handles all three classes automatically based on what is present in each
staged folder.

For diffusion images, also applies face-crop before adding to main dataset.

Usage:
    python scripts/add_staged_to_dataset.py
    python scripts/add_staged_to_dataset.py --dry-run   # preview only, no changes
"""

import argparse
import csv
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

STAGED = {
    "real":      (Path("dataset/real_staged"),      Path("dataset/real"),            "real",      0),
    "gan":       (Path("dataset/gan_staged"),        Path("dataset/gan"),             "gan",       1),
    "diffusion": (Path("dataset/diffusion_staged"),  Path("dataset/diffusion"),         "diffusion", 2),
}
SPLITS_DIR = Path("splits")
SEED       = 42

_cascade = None


def _get_cascade():
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    return _cascade


def _face_crop(img_path: Path, out_size: int = 512) -> Image.Image:
    pil_img = Image.open(img_path).convert("RGB")
    arr = np.array(pil_img)
    h, w = arr.shape[:2]
    gray  = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    faces = _get_cascade().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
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
        arr  = arr[:side, (w - side) // 2:(w - side) // 2 + side]
    return Image.fromarray(arr).resize((out_size, out_size), Image.LANCZOS)


def _load_existing_paths():
    existing = set()
    for split in ["train.csv", "val.csv", "test.csv"]:
        p = SPLITS_DIR / split
        if p.exists():
            with open(p) as f:
                for row in csv.DictReader(f):
                    existing.add(Path(row["path"]).name)
    return existing


def _next_index(dest_dir: Path, prefix: str) -> int:
    """Return the next sequential index for files named <prefix>_NNNN.jpg in dest_dir."""
    existing = list(dest_dir.glob(f"{prefix}_*.jpg")) if dest_dir.exists() else []
    if not existing:
        return 0
    indices = []
    for f in existing:
        stem = f.stem  # e.g. "real_0149"
        parts = stem.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            indices.append(int(parts[1]))
    return max(indices) + 1 if indices else 0


def _load_split_rows():
    splits = {}
    for split in ["train.csv", "val.csv", "test.csv"]:
        p = SPLITS_DIR / split
        rows = []
        if p.exists():
            with open(p) as f:
                rows = list(csv.DictReader(f))
        splits[split] = rows
    return splits


def _write_splits(splits: dict):
    for fname, rows in splits.items():
        with open(SPLITS_DIR / fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["path", "label"])
            w.writeheader()
            w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview changes without writing anything")
    args = parser.parse_args()
    dry  = args.dry_run

    if dry:
        print("DRY RUN — no files will be moved or written\n")

    existing_names = _load_existing_paths()
    splits         = _load_split_rows()
    rng            = random.Random(SEED)

    total_added = 0

    for class_name, (staged_dir, dest_dir, prefix, label) in STAGED.items():
        if not staged_dir.exists():
            continue

        imgs = sorted(staged_dir.glob("*.jpg")) + sorted(staged_dir.glob("*.png"))
        new_imgs = [p for p in imgs if p.name not in existing_names]

        if not new_imgs:
            print(f"{class_name}: nothing new in {staged_dir}/")
            continue

        print(f"{class_name}: {len(new_imgs)} new images found in {staged_dir}/")

        if not dry:
            dest_dir.mkdir(parents=True, exist_ok=True)

        next_idx = _next_index(dest_dir, prefix)

        new_rows = []
        for i, src in enumerate(new_imgs):
            dst = dest_dir / f"{prefix}_{next_idx + i:04d}.jpg"
            if not dry:
                if class_name == "diffusion":
                    _face_crop(src).save(dst, quality=95)
                else:
                    shutil.copy2(src, dst)
            new_rows.append({"path": str(dst), "label": str(label)})

        # Assign to splits: 70% train, 15% val, 15% test (stratified)
        rng.shuffle(new_rows)
        n      = len(new_rows)
        n_val  = max(1, round(n * 0.15))
        n_test = max(1, round(n * 0.15))
        n_train = n - n_val - n_test

        splits["train.csv"].extend(new_rows[:n_train])
        splits["val.csv"].extend(new_rows[n_train:n_train + n_val])
        splits["test.csv"].extend(new_rows[n_train + n_val:])

        print(f"  added to splits: train={n_train}  val={n_val}  test={n_test}")
        total_added += n

    if total_added == 0:
        print("Nothing to add.")
        return

    if not dry:
        _write_splits(splits)
        print(f"\nSplit CSVs updated.")

    print(f"\nTotal images added: {total_added}")
    print()
    print("Class counts across all splits after update:")
    all_rows = splits["train.csv"] + splits["val.csv"] + splits["test.csv"]
    for lbl, name in [(0, "real"), (1, "gan"), (2, "diffusion")]:
        n = sum(1 for r in all_rows if r["label"] == str(lbl))
        print(f"  {name:<12} {n}")

    if not dry:
        print()
        print("Next steps:")
        print("  1. Run: python src/visualize.py   (regenerate dataset PNGs)")
        print("  2. Run: ./run_all.sh               (retrain all 4 configs)")


if __name__ == "__main__":
    main()
