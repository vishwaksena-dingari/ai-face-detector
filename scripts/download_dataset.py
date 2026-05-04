"""
Dataset downloader for AI-Generated Image Detection project.

Downloads ~150 images per class into dataset/real, dataset/gan, dataset/diffusion.

Sources:
  real/      → FFHQ (Flickr Faces HQ) via HuggingFace: bitmind/FFHQ — 1024×1024
  gan/       → ThisPersonDoesNotExist.com (StyleGAN2) — 1024×1024
  diffusion/ → bitmind benchmark collections (HuggingFace, no credentials required):
               bitmind/bm-realvisxl → bitmind/bm-sdxl → bitmind/bm-diffusion
               All 1024×1024. Filtered: ≥512px, <15% black, exactly 1 frontal face.

No API keys or Kaggle credentials required. All sources are public HuggingFace datasets.

Usage:
  python scripts/download_dataset.py              # download all classes
  python scripts/download_dataset.py --real       # real only
  python scripts/download_dataset.py --gan        # GAN only
  python scripts/download_dataset.py --diffusion  # diffusion only
"""

import argparse
import os
import shutil
import time
import requests
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from io import BytesIO
from tqdm import tqdm

_cascade = None

def _frontal_cascade():
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return _cascade

def _exactly_one_frontal_face(pil_img) -> bool:
    """Return True iff image contains exactly one detectable frontal face."""
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    ratio = 512 / max(h, w)
    img_s = cv2.resize(img, (int(w * ratio), int(h * ratio)))
    gray = cv2.cvtColor(img_s, cv2.COLOR_BGR2GRAY)
    faces = _frontal_cascade().detectMultiScale(gray, 1.1, 4, minSize=(40, 40))
    return len(faces) == 1

TARGET = 150
BASE_DIR = Path("dataset")
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}


def setup_dirs():
    for cls in ["real", "gan", "diffusion"]:
        (BASE_DIR / cls).mkdir(parents=True, exist_ok=True)


def count_images(folder: Path) -> int:
    return len([f for f in folder.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}])


# ── 1. REAL FACES — FFHQ via HuggingFace ─────────────────────────────────────

def download_real_faces(target=TARGET):
    """Download FFHQ real faces from HuggingFace bitmind/FFHQ (1024×1024)."""
    print("\n[1/3] Downloading REAL face photos from FFHQ (HuggingFace: bitmind/FFHQ)...")
    save_dir = BASE_DIR / "real"
    existing = count_images(save_dir)
    if existing >= target:
        print(f"  Already have {existing} real images. Skipping.")
        return existing

    from datasets import load_dataset

    # Primary: bitmind/FFHQ at 1024×1024
    for ds_name in ("bitmind/FFHQ", "bitmind/ffhq-256"):
        try:
            needed = target - existing
            count = existing
            print(f"  Streaming {ds_name} (need {needed} more)...")
            ds = load_dataset(ds_name, split="train", streaming=True)
            pbar = tqdm(total=needed, desc=f"  FFHQ real faces ({ds_name.split('/')[1]})")
            for item in ds:
                if count >= target:
                    break
                img = item.get("image") or item.get("img")
                if img is None:
                    continue
                if not hasattr(img, "save"):
                    img = Image.fromarray(img)
                img = img.convert("RGB")
                if img.size[0] < 64:
                    continue
                img.save(save_dir / f"real_{count:04d}.jpg", quality=95)
                count += 1
                pbar.update(1)
            pbar.close()
            if count > existing:
                print(f"  ✓ {count} FFHQ real face images saved to {save_dir}/")
                return count
        except Exception as e:
            print(f"  {ds_name} failed: {str(e)[:120]}")

    print("\n  MANUAL OPTION: Download FFHQ thumbnails from Kaggle:")
    print("    kaggle datasets download -d arnaud58/flickrfaces")
    print("    Unzip into dataset/real/ and rename to real_0000.jpg etc.")
    return existing


# ── 2. GAN FACES — ThisPersonDoesNotExist ────────────────────────────────────

def download_gan_faces(target=TARGET):
    """Download StyleGAN2 faces from ThisPersonDoesNotExist.com."""
    print("\n[2/3] Downloading GAN faces from ThisPersonDoesNotExist.com (StyleGAN2)...")
    save_dir = BASE_DIR / "gan"
    existing = count_images(save_dir)
    if existing >= target:
        print(f"  Already have {existing} GAN images. Skipping.")
        return existing

    needed = target - existing
    count = existing
    failed = 0

    pbar = tqdm(total=needed, desc="  GAN faces (TPDNE)")
    for _ in range(needed + 20):
        if count >= target:
            break
        try:
            resp = requests.get(
                "https://thispersondoesnotexist.com",
                headers=HEADERS,
                timeout=15,
            )
            content_type = resp.headers.get("Content-Type", "")
            if resp.status_code == 200 and content_type.startswith("image"):
                img = Image.open(BytesIO(resp.content)).convert("RGB")
                if img.size[0] >= 256:
                    img.save(save_dir / f"gan_{count:04d}.jpg", quality=95)
                    count += 1
                    pbar.update(1)
            else:
                failed += 1
        except Exception:
            failed += 1
        time.sleep(1.5)
    pbar.close()

    print(f"  ✓ {count} GAN face images saved to {save_dir}/  (failed attempts: {failed})")
    return count


# ── 3. DIFFUSION FACES — SFHQ via Kaggle ────────────────────────────────────

def download_diffusion_faces(target=TARGET):
    """Download diffusion-generated faces at 1024×1024 from HuggingFace (bitmind benchmark sets)."""
    print("\n[3/3] Downloading Diffusion faces from HuggingFace (bitmind/bm-realvisxl, 1024×1024)...")
    save_dir = BASE_DIR / "diffusion_raw"
    existing = count_images(save_dir)
    if existing >= target:
        print(f"  Already have {existing} diffusion images. Skipping.")
        return existing

    import numpy as np
    from datasets import load_dataset

    # Priority order — all are 1024×1024 diffusion faces, no credentials required.
    # bm-realvisxl: RealVisXL (hyper-realistic SDXL LoRA) — photorealistic, hardest to detect.
    # bm-sdxl:      Standard SDXL faces.
    # bm-diffusion: Generic diffusion faces (SD 1.x / 2.x variants).
    hf_datasets = [
        "bitmind/bm-realvisxl",
        "bitmind/bm-sdxl",
        "bitmind/bm-diffusion",
    ]

    for ds_name in hf_datasets:
        try:
            needed = target - existing
            count = existing
            short = ds_name.split("/")[1]
            print(f"  Streaming {short} (need {needed} more)...")
            ds = load_dataset(ds_name, split="train", streaming=True)
            pbar = tqdm(total=needed, desc=f"  Diffusion faces ({short})")
            for item in ds:
                if count >= target:
                    break
                img = item.get("image") or item.get("img")
                if img is None:
                    continue
                if not hasattr(img, "save"):
                    img = Image.fromarray(img)
                img = img.convert("RGB")
                if img.size[0] < 512:  # require ≥512×512
                    continue
                # Skip images with >15% pure-black pixels (corrupted patches)
                arr = np.array(img)
                if float(np.mean(np.all(arr < 10, axis=2))) > 0.15:
                    continue
                # Face filter: must contain exactly 1 frontal face (no group shots, no non-face)
                if not _exactly_one_frontal_face(img):
                    continue
                img.save(save_dir / f"diffusion_{count:04d}.jpg", quality=95)
                count += 1
                pbar.update(1)
            pbar.close()
            if count > existing:
                print(f"  ✓ {count} diffusion face images saved to {save_dir}/")
                return count
        except Exception as e:
            print(f"  {ds_name} failed: {str(e)[:120]}")

    # Fallback: Kaggle SFHQ
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        try:
            import subprocess, tempfile
            tmp = Path(tempfile.mkdtemp())
            result = subprocess.run(
                ["kaggle", "datasets", "download", "-d", "selfishgene/synthetic-faces-high-quality",
                 "--path", str(tmp), "--unzip"],
                capture_output=True, text=True, timeout=300,
            )
            if result.returncode == 0:
                all_imgs = sorted([f for f in tmp.rglob("*") if f.suffix.lower() in {".jpg", ".jpeg", ".png"}])
                count = existing
                pbar = tqdm(total=target - existing, desc="  Diffusion faces (SFHQ Kaggle)")
                for src in all_imgs:
                    if count >= target:
                        break
                    try:
                        img = Image.open(src).convert("RGB")
                        if img.size[0] >= 128:
                            img.save(save_dir / f"diffusion_{count:04d}.jpg", quality=95)
                            count += 1
                            pbar.update(1)
                    except Exception:
                        continue
                pbar.close()
                shutil.rmtree(tmp, ignore_errors=True)
                print(f"  ✓ {count} SFHQ diffusion face images saved to {save_dir}/")
                return count
        except Exception as e:
            print(f"  Kaggle SFHQ fallback failed: {e}")

    print("\n  MANUAL OPTIONS:")
    print("  A) Set up Kaggle: kaggle.com → Account → API Token → ~/.kaggle/kaggle.json")
    print("     Then: kaggle datasets download -d selfishgene/synthetic-faces-high-quality")
    print("  B) Generate ~150 images via Replicate SDXL (~$3):")
    print("     pip install replicate && export REPLICATE_API_TOKEN=...")
    print("     python src/synthesize.py --replicate --n_gan 0 --n_diff 150")
    return existing


# ── SUMMARY ───────────────────────────────────────────────────────────────────

def print_summary():
    print("\n" + "=" * 54)
    print("  DATASET SUMMARY")
    print("=" * 54)
    total = 0
    all_ok = True
    for cls in ["real", "gan", "diffusion"]:
        folder = BASE_DIR / cls
        n = count_images(folder) if folder.exists() else 0
        total += n
        ok = n >= 100
        if not ok:
            all_ok = False
        status = "✓ OK" if ok else f"✗ ONLY {n} — needs manual top-up"
        print(f"  {cls:<12}: {n:>4} images   {status}")
    print(f"  {'TOTAL':<12}: {total:>4} images")
    print("=" * 54)
    if all_ok:
        print("\n  Next steps:")
        print("  1. python deduplicate.py        (dry-run — check for duplicates)")
        print("  2. python deduplicate.py --delete (remove them)")
        print("  3. python prepare_splits.py     (create train/val/test CSVs)")
    else:
        print("\n  Some classes need more images. Re-run or collect manually.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Image Detector — Dataset Downloader")
    parser.add_argument("--real", action="store_true", help="Download real faces only")
    parser.add_argument("--gan", action="store_true", help="Download GAN faces only")
    parser.add_argument("--diffusion", action="store_true", help="Download diffusion faces only")
    parser.add_argument("--target", type=int, default=TARGET, help=f"Target images per class (default: {TARGET})")
    args = parser.parse_args()

    # If no specific class flag, download all
    do_all = not (args.real or args.gan or args.diffusion)

    print("=" * 54)
    print("  AI Image Detection — Dataset Downloader")
    print(f"  Target: {args.target} images × 3 classes")
    print("=" * 54)

    setup_dirs()

    if do_all or args.real:
        download_real_faces(args.target)
    if do_all or args.gan:
        download_gan_faces(args.target)
    if do_all or args.diffusion:
        download_diffusion_faces(args.target)

    print_summary()
