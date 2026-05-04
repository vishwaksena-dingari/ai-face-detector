"""
Build the synthesized training set for Config 3 and Config 4.

All local dataset images are already in train/val/test splits, so synthesized
images are downloaded fresh from external sources:

  Extra GAN       → ThisPersonDoesNotExist.com (StyleGAN2), fresh per-request
  Extra diffusion → bitmind/stable-diffusion-xl (HuggingFace, 1024×1024, unused so far)

Face-quality filter applied to both sources (frontal cascade, must detect ≥1 face).

Diffusion skip tracking:
  splits/synth_state.json records how many stream items were scanned in the last run.
  On each new run, --skip_diff is automatically read from that file so we never
  re-fetch the same diffusion images. Override with --skip_diff N to force a specific offset.

GAN duplicates:
  TPDNE is a random API — no index to skip. Use the dedup cross-check after download:
    python scripts/deduplicate.py --synth

Usage:
  python src/synthesize.py                         # default: 75 GAN + 75 diffusion
  python src/synthesize.py --n_gan 50 --n_diff 100
  python src/synthesize.py --skip_diff 200         # manual override of diffusion start index
"""

import os
# Suppress resource_tracker warning from HuggingFace streaming dataset cleanup
os.environ.setdefault('PYTHONWARNINGS', 'ignore::UserWarning')

import argparse
import csv
import json
import time
import numpy as np
import requests
import cv2
from io import BytesIO
from pathlib import Path
from PIL import Image
from tqdm import tqdm

STATE_FILE = Path("splits/synth_state.json")


def _load_diff_skip() -> int:
    """Return the diffusion stream offset saved from the last run (0 if none)."""
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text()).get("diff_next_skip", 0)
        except Exception:
            pass
    return 0


def _save_diff_skip(items_scanned: int):
    """Persist the total items scanned so the next run starts past this point."""
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    existing = 0
    if STATE_FILE.exists():
        try:
            existing = json.loads(STATE_FILE.read_text()).get("diff_next_skip", 0)
        except Exception:
            pass
    data = {"diff_next_skip": existing + items_scanned}
    STATE_FILE.write_text(json.dumps(data, indent=2))
    print(f"  Saved diffusion state: next run will skip {data['diff_next_skip']} stream items")

BASE_DIR = Path("dataset")
SYNTH_DIR = BASE_DIR / "synthesized"
SPLITS_DIR = Path("splits")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}

_cascade = None

def _get_cascade():
    """Return the lazily-loaded OpenCV Haar cascade classifier (singleton)."""
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return _cascade

def _has_face(pil_img) -> bool:
    """Return True if image has at least one detectable frontal face."""
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    ratio = 512 / max(h, w)
    img_s = cv2.resize(img, (int(w * ratio), int(h * ratio)))
    gray = cv2.cvtColor(img_s, cv2.COLOR_BGR2GRAY)
    faces = _get_cascade().detectMultiScale(gray, 1.1, 4, minSize=(40, 40))
    return len(faces) >= 1


def download_extra_gan(n: int) -> list[dict]:
    """Download n fresh StyleGAN2 faces from ThisPersonDoesNotExist.com."""
    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    rows, count, failed = [], 0, 0
    pbar = tqdm(total=n, desc="  Synth GAN (TPDNE)")
    for _ in range(n + 30):
        if count >= n:
            break
        try:
            resp = requests.get("https://thispersondoesnotexist.com", headers=HEADERS, timeout=15)
            if resp.status_code == 200 and resp.headers.get("Content-Type", "").startswith("image"):
                img = Image.open(BytesIO(resp.content)).convert("RGB")
                if img.size[0] >= 512 and _has_face(img):
                    dst = SYNTH_DIR / f"synth_gan_{count:04d}.jpg"
                    img.save(dst, quality=95)
                    rows.append({"path": str(dst), "label": 1})
                    count += 1
                    pbar.update(1)
            else:
                failed += 1
        except Exception:
            failed += 1
        time.sleep(1.5)
    pbar.close()
    print(f"  Saved {count} extra GAN images (failed attempts: {failed})")
    return rows


def download_extra_diffusion(n: int, skip: int = 0) -> tuple[list[dict], int]:
    """
    Stream n fresh diffusion faces from bitmind/stable-diffusion-xl (HuggingFace).

    skip: skip the first N items from the stream to avoid any overlap with
    previously cached items (auto-read from splits/synth_state.json if not set).

    Returns (rows, items_scanned_this_run) so the caller can persist the offset.
    """
    from datasets import load_dataset

    SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    rows, count, items_scanned = [], 0, 0
    pbar = tqdm(total=n, desc="  Synth Diffusion (bitmind/stable-diffusion-xl)")

    ds = load_dataset("bitmind/stable-diffusion-xl", split="train", streaming=True)
    skipped = 0
    for item in ds:
        if count >= n:
            break
        if skipped < skip:
            skipped += 1
            items_scanned += 1
            continue
        items_scanned += 1
        img = item.get("image") or item.get("img")
        if img is None:
            continue
        if not hasattr(img, "save"):
            img = Image.fromarray(img)
        img = img.convert("RGB")
        if img.size[0] < 512:
            continue
        arr = np.array(img)
        if float(np.mean(np.all(arr < 10, axis=2))) > 0.15:
            continue
        if not _has_face(img):
            continue
        dst = SYNTH_DIR / f"synth_diff_{count:04d}.jpg"
        img.save(dst, quality=95)
        rows.append({"path": str(dst), "label": 2})
        count += 1
        pbar.update(1)
    pbar.close()
    print(f"  Saved {count} extra diffusion images (scanned {items_scanned} stream items)")
    return rows, items_scanned


def write_synthesized_csv(rows: list[dict]):
    """Write rows to splits/synthesized.csv with columns path and label."""
    out_path = SPLITS_DIR / "synthesized.csv"
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Wrote {len(rows)} rows → {out_path}")


def rebuild_csv():
    """Rebuild splits/synthesized.csv from whatever images exist in dataset/synthesized/."""
    if not SYNTH_DIR.exists():
        print(f"ERROR: {SYNTH_DIR} does not exist")
        return
    rows = []
    for f in sorted(SYNTH_DIR.glob("synth_gan_*.jpg")):
        rows.append({"path": str(f), "label": 1})
    for f in sorted(SYNTH_DIR.glob("synth_diff_*.jpg")):
        rows.append({"path": str(f), "label": 2})
    write_synthesized_csv(rows)
    print(f"  {len([r for r in rows if r['label']==1])} GAN + {len([r for r in rows if r['label']==2])} diffusion images")


def main():
    """Parse CLI args and orchestrate GAN + diffusion download, CSV write, and state save."""
    parser = argparse.ArgumentParser(description="Build synthesized training set for Configs 3/4")
    parser.add_argument("--n_gan", type=int, default=75, help="Extra GAN images (default: 75)")
    parser.add_argument("--n_diff", type=int, default=75, help="Extra diffusion images (default: 75)")
    parser.add_argument("--skip_diff", type=int, default=None,
                        help="Skip first N diffusion stream items (default: auto-read from splits/synth_state.json)")
    parser.add_argument("--rebuild-csv", action="store_true",
                        help="Rebuild splits/synthesized.csv from existing dataset/synthesized/ images (no download)")
    args = parser.parse_args()

    if args.rebuild_csv:
        print("Rebuilding synthesized.csv from existing images...")
        rebuild_csv()
        return

    # Auto-read diffusion skip offset from state file if not explicitly set
    skip_diff = args.skip_diff if args.skip_diff is not None else _load_diff_skip()
    if skip_diff > 0:
        print(f"  Diffusion stream: starting at item {skip_diff} (from synth_state.json)")

    print(f"Building synthesized training set: {args.n_gan} GAN + {args.n_diff} diffusion")

    rows = []
    rows += download_extra_gan(args.n_gan)
    diff_rows, items_scanned = download_extra_diffusion(args.n_diff, skip=skip_diff)
    rows += diff_rows

    write_synthesized_csv(rows)
    _save_diff_skip(items_scanned)

    print(f"Total synthesized images: {len(rows)}, saved to {SYNTH_DIR}/")


if __name__ == "__main__":
    import os
    main()
    os._exit(0)  # HuggingFace streaming iterators hang on GC; force clean exit
