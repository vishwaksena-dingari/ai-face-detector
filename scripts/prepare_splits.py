"""
Create stratified train/val/test splits for the AI Image Detector dataset.

Reads images from dataset/real/, dataset/gan/, dataset/diffusion/
Outputs splits/train.csv, splits/val.csv, splits/test.csv

Each CSV has columns: path, label (0=real, 1=gan, 2=diffusion)

Usage:
  python scripts/prepare_splits.py                   # 70/15/15 split
  python scripts/prepare_splits.py --train 0.7 --val 0.15 --test 0.15
  python scripts/prepare_splits.py --seed 42
"""

import argparse
import csv
import random
from pathlib import Path

BASE_DIR = Path("dataset")
SPLITS_DIR = Path("splits")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

CLASSES = {"real": 0, "gan": 1, "diffusion": 2}


def gather_images(cls_dir: Path, label: int) -> list[dict]:
    files = sorted([f for f in cls_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS])
    return [{"path": str(f), "label": label} for f in files]


def stratified_split(
    items: list[dict],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> tuple[list[dict], list[dict], list[dict]]:
    rng = random.Random(seed)
    shuffled = items[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = round(n * train_ratio)
    n_val = round(n * val_ratio)
    train = shuffled[:n_train]
    val = shuffled[n_train:n_train + n_val]
    test = shuffled[n_train + n_val:]
    return train, val, test


def write_csv(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"  → {path}  ({len(rows)} rows)")


def main():
    parser = argparse.ArgumentParser(description="Create stratified train/val/test splits")
    parser.add_argument("--train", type=float, default=0.70, help="Train ratio (default: 0.70)")
    parser.add_argument("--val", type=float, default=0.15, help="Val ratio (default: 0.15)")
    parser.add_argument("--test", type=float, default=0.15, help="Test ratio (default: 0.15)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    assert abs(args.train + args.val + args.test - 1.0) < 1e-6, "Ratios must sum to 1.0"

    print(f"Preparing splits: {args.train:.0%} / {args.val:.0%} / {args.test:.0%}  (seed={args.seed})")

    all_train, all_val, all_test = [], [], []

    for cls_name, label in CLASSES.items():
        cls_dir = BASE_DIR / cls_name
        if not cls_dir.exists():
            print(f"\n  WARNING: {cls_dir}/ does not exist — skipping")
            continue

        items = gather_images(cls_dir, label)
        if not items:
            print(f"\n  WARNING: {cls_dir}/ is empty — skipping")
            continue

        train, val, test = stratified_split(items, args.train, args.val, args.seed)
        all_train.extend(train)
        all_val.extend(val)
        all_test.extend(test)

        print(f"\n  {cls_name:<12}: {len(items):>4} total  →  "
              f"train={len(train)}, val={len(val)}, test={len(test)}")

    # Shuffle each split (so classes are interleaved, not blocked)
    rng = random.Random(args.seed + 1)
    for split in (all_train, all_val, all_test):
        rng.shuffle(split)

    print("\n  Writing CSVs...")
    write_csv(all_train, SPLITS_DIR / "train.csv")
    write_csv(all_val, SPLITS_DIR / "val.csv")
    write_csv(all_test, SPLITS_DIR / "test.csv")

    print(f"\nTotal: train={len(all_train)}, val={len(all_val)}, test={len(all_test)}")
    print("Label map: 0=real, 1=gan, 2=diffusion")


if __name__ == "__main__":
    main()
