#!/usr/bin/env python3
"""
Download diffusion face images to a staging folder for manual review.

Streams from bitmind/stable-diffusion-xl (HuggingFace) with a strict
face-quality filter. Only images where the detected face covers >= 15%
of the image area are kept (eliminates body shots, landscapes, etc).

After running:
    1. Open dataset/diffusion_staged/ and delete any bad images
    2. Run: python add_staged_to_dataset.py

Usage:
    python scripts/download_diffusion_staged.py           # default: 75 images
    python scripts/download_diffusion_staged.py --n 100
    python scripts/download_diffusion_staged.py --n 50 --skip 500
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

STAGED_DIR = Path("dataset/diffusion_staged")

_cascade = None


def _get_cascade():
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    return _cascade


def _is_good_face(pil_img: Image.Image) -> bool:
    """
    Strict two-pass filter:
      1. Image must be at least 512x512
      2. Must have a detectable frontal face
      3. Face bounding box must cover >= 15% of image (rules out body shots
         where the face is a small element in a large composition)
    """
    if pil_img.size[0] < 512 or pil_img.size[1] < 512:
        return False

    arr = np.array(pil_img)
    h, w = arr.shape[:2]

    if float(np.mean(np.all(arr < 10, axis=2))) > 0.10:
        return False

    gray  = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    faces = _get_cascade().detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=4, minSize=(50, 50)
    )

    if len(faces) == 0:
        return False

    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    return (fw * fh) / (w * h) >= 0.15


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n",    type=int, default=75,
                        help="Number of good images to collect (default: 75)")
    parser.add_argument("--skip", type=int, default=0,
                        help="Skip first N items from the stream to avoid overlap")
    args = parser.parse_args()

    STAGED_DIR.mkdir(parents=True, exist_ok=True)

    existing   = sorted(STAGED_DIR.glob("staged_diff_*.jpg"))
    start_idx  = len(existing)

    print(f"Target: {args.n} clean face images")
    print(f"Filter: haarcascade face detection + face area >= 15% of image")
    print(f"Output: {STAGED_DIR}/  (starting at index {start_idx})")
    print(f"Streaming from bitmind/stable-diffusion-xl ...\n")

    ds      = load_dataset("bitmind/stable-diffusion-xl", split="train", streaming=True)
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

        img = item.get("image") or item.get("img")
        if img is None:
            continue
        if not hasattr(img, "save"):
            img = Image.fromarray(img)
        img = img.convert("RGB")

        if not _is_good_face(img):
            continue

        dst = STAGED_DIR / f"staged_diff_{start_idx + count:04d}.jpg"
        img.save(dst, quality=95)
        count += 1
        pbar.update(1)
        pbar.set_postfix(scanned=scanned, kept=count, ratio=f"{count/scanned:.1%}")

    pbar.close()

    print(f"\nScanned {scanned} images, kept {count} ({count/max(scanned,1):.1%} pass rate)")
    print(f"Saved to {STAGED_DIR}/")


if __name__ == "__main__":
    main()
