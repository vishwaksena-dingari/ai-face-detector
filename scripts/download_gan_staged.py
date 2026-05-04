#!/usr/bin/env python3
"""
Download extra GAN face images to a staging folder for manual review.

Downloads fresh StyleGAN2 faces from ThisPersonDoesNotExist.com.
Each request returns a unique 1024x1024 face — no filtering needed
since TPDNE always produces tight face crops.

After running:
    1. Open dataset/gan_staged/ and delete any bad images
    2. Run: python add_staged_to_dataset.py

Usage:
    python scripts/download_gan_staged.py           # default: 75 images
    python scripts/download_gan_staged.py --n 100
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import requests
from io import BytesIO
from PIL import Image
from tqdm import tqdm

STAGED_DIR = Path("dataset/gan_staged")
HEADERS    = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}

_cascade = None


def _get_cascade():
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    return _cascade


def _has_face(pil_img: Image.Image) -> bool:
    arr   = np.array(pil_img)
    ratio = 512 / max(arr.shape[:2])
    small = cv2.resize(arr, (int(arr.shape[1] * ratio), int(arr.shape[0] * ratio)))
    gray  = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    faces = _get_cascade().detectMultiScale(gray, 1.1, 4, minSize=(40, 40))
    return len(faces) >= 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=75,
                        help="Number of images to download (default: 75)")
    args = parser.parse_args()

    STAGED_DIR.mkdir(parents=True, exist_ok=True)

    existing  = sorted(STAGED_DIR.glob("staged_gan_*.jpg"))
    start_idx = len(existing)

    print(f"Target: {args.n} GAN face images from ThisPersonDoesNotExist.com")
    print(f"Output: {STAGED_DIR}/  (starting at index {start_idx})")
    print(f"Note: TPDNE always produces tight face crops — failure rate is very low\n")

    count  = 0
    failed = 0
    pbar   = tqdm(total=args.n, desc="downloaded", unit="img")

    while count < args.n:
        try:
            resp = requests.get(
                "https://thispersondoesnotexist.com",
                headers=HEADERS, timeout=15
            )
            if resp.status_code == 200 and resp.headers.get("Content-Type", "").startswith("image"):
                img = Image.open(BytesIO(resp.content)).convert("RGB")
                if img.size[0] >= 512 and _has_face(img):
                    dst = STAGED_DIR / f"staged_gan_{start_idx + count:04d}.jpg"
                    img.save(dst, quality=95)
                    count += 1
                    pbar.update(1)
                else:
                    failed += 1
            else:
                failed += 1
        except Exception:
            failed += 1

        time.sleep(1.2)

    pbar.close()

    print(f"\nDownloaded {count} images  (failed/skipped: {failed})")
    print(f"Saved to {STAGED_DIR}/")


if __name__ == "__main__":
    main()
