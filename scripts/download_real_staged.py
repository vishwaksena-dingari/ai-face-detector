#!/usr/bin/env python3
"""
Download extra real face images to a staging folder for manual review.

Streams from bitmind/FFHQ (HuggingFace) — same source as the existing
dataset/real/ images, but uses --skip to jump past already-downloaded images.

Default --skip 150 avoids overlap with the 150 images already in dataset/real/.

After running:
    1. Open dataset/real_staged/ and delete any bad images
    2. Run: python add_staged_to_dataset.py

Usage:
    python scripts/download_real_staged.py                  # default: 75 images, skip 150
    python scripts/download_real_staged.py --n 100
    python scripts/download_real_staged.py --n 75 --skip 300
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

STAGED_DIR = Path("dataset/real_staged")

_cascade = None


def _get_cascade():
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    return _cascade


def _is_good_face(pil_img: Image.Image) -> bool:
    """FFHQ images are already tight face crops, so the bar is lower."""
    if min(pil_img.size) < 128:
        return False
    arr   = np.array(pil_img)
    gray  = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    faces = _get_cascade().detectMultiScale(gray, 1.1, 4, minSize=(30, 30))
    return len(faces) >= 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n",    type=int, default=75,
                        help="Number of good images to collect (default: 75)")
    parser.add_argument("--skip", type=int, default=150,
                        help="Skip first N items from stream (default: 150 to avoid the already-downloaded images)")
    args = parser.parse_args()

    STAGED_DIR.mkdir(parents=True, exist_ok=True)

    existing  = sorted(STAGED_DIR.glob("staged_real_*.jpg"))
    start_idx = len(existing)

    print(f"Target: {args.n} real face images from bitmind/FFHQ (same source as dataset/real/)")
    print(f"Skipping first {args.skip} items to avoid overlap with existing images")
    print(f"Output: {STAGED_DIR}/  (starting at index {start_idx})")
    print()

    ds      = load_dataset("bitmind/FFHQ", split="train", streaming=True)
    count   = 0
    scanned = 0
    skipped = 0

    pbar = tqdm(total=args.n, desc="good faces found", unit="img")

    for item in ds:
        if count >= args.n:
            break

        if skipped < args.skip:
            skipped += 1
            continue

        scanned += 1

        img = item.get("image") or item.get("img") or item.get("pixel_values")
        if img is None:
            continue
        if not hasattr(img, "save"):
            img = Image.fromarray(img)
        img = img.convert("RGB")

        if not _is_good_face(img):
            continue

        dst = STAGED_DIR / f"staged_real_{start_idx + count:04d}.jpg"
        img.resize((256, 256), Image.LANCZOS).save(dst, quality=95)
        count += 1
        pbar.update(1)
        pbar.set_postfix(scanned=scanned, kept=count, ratio=f"{count/scanned:.1%}")

    pbar.close()

    print(f"\nScanned {scanned} images, kept {count} ({count/max(scanned,1):.1%} pass rate)")
    print(f"Saved to {STAGED_DIR}/")


if __name__ == "__main__":
    main()
