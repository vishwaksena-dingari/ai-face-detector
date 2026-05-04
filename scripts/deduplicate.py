"""
Duplicate detection and removal for the AI-Generated Image Detection dataset.

Two levels of detection:
  1. Exact duplicates  — identical file content (MD5 hash)
  2. Near-duplicates   — same image at different resolutions/compressions (perceptual hash)

Modes:
  Within-class scan (default):
    Finds duplicates inside dataset/real/, dataset/gan/, dataset/diffusion/

  Staged cross-check (--staged):
    Finds staged images that already exist in the main dataset.
    Reports which staged images to delete before running add_staged_to_dataset.py.

  Synthesized check (--synth):
    1. Finds duplicates within dataset/synthesized/ itself
    2. Cross-checks dataset/synthesized/ against all main dataset classes (real/gan/diffusion)
    Run this after pre-fetching synthesized images and before starting training.

Usage:
  python scripts/deduplicate.py                    # scan all classes, dry-run
  python scripts/deduplicate.py --delete           # actually delete within-class duplicates
  python scripts/deduplicate.py --class gan        # scan only one class
  python scripts/deduplicate.py --staged           # cross-check staged vs main (dry-run)
  python scripts/deduplicate.py --staged --delete  # also delete the staged duplicates
  python scripts/deduplicate.py --synth            # check synthesized/ internally + vs main (dry-run)
  python scripts/deduplicate.py --synth --delete   # also delete synthesized duplicates
  python scripts/deduplicate.py --threshold 8      # pHash distance threshold (default 8)
"""

import argparse
import hashlib
from pathlib import Path
from collections import defaultdict

import imagehash
from PIL import Image
from tqdm import tqdm

BASE_DIR = Path("dataset")
CLASSES  = ["real", "gan", "diffusion"]
STAGED   = {"real": "real_staged", "gan": "gan_staged", "diffusion": "diffusion_staged"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def phash(path: Path) -> imagehash.ImageHash:
    return imagehash.phash(Image.open(path).convert("RGB"))


def scan_class(class_dir: Path, threshold: int = 8, delete: bool = False):
    files = [f for f in class_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS]
    if not files:
        print(f"  {class_dir.name}: no images found")
        return 0, 0

    print(f"\n  Scanning {class_dir.name}/ ({len(files)} images)...")

    md5_map: dict[str, list[Path]] = defaultdict(list)
    for f in tqdm(files, desc="    MD5", leave=False):
        md5_map[md5(f)].append(f)

    exact_dupes = [paths for paths in md5_map.values() if len(paths) > 1]
    exact_count = sum(len(p) - 1 for p in exact_dupes)

    hashes: list[tuple[imagehash.ImageHash, Path]] = []
    for f in tqdm(files, desc="    pHash", leave=False):
        try:
            hashes.append((phash(f), f))
        except Exception:
            pass

    near_dupes: list[list[Path]] = []
    visited: set[str] = set()
    for i, (h1, p1) in enumerate(hashes):
        if str(p1) in visited:
            continue
        group = [p1]
        for j, (h2, p2) in enumerate(hashes):
            if i == j or str(p2) in visited:
                continue
            if h1 - h2 <= threshold:
                group.append(p2)
                visited.add(str(p2))
        if len(group) > 1:
            visited.add(str(p1))
            near_dupes.append(group)

    near_count = sum(len(g) - 1 for g in near_dupes)

    print(f"    Exact duplicates : {exact_count}")
    print(f"    Near-duplicates  : {near_count} (pHash threshold={threshold})")

    to_delete: set[Path] = set()
    for group in exact_dupes + near_dupes:
        keeper = sorted(group, key=lambda p: p.stat().st_size, reverse=True)[0]
        to_delete.update(p for p in group if p != keeper)

    to_delete_list = sorted(to_delete)
    if to_delete_list:
        print(f"    Will delete {len(to_delete_list)} files (keeping highest-quality copy)")
        for p in to_delete_list[:5]:
            print(f"      - {p.name}")
        if len(to_delete_list) > 5:
            print(f"      ... and {len(to_delete_list) - 5} more")
        if delete:
            for p in to_delete_list:
                p.unlink(missing_ok=True)
            print(f"    Deleted {len(to_delete_list)} duplicates.")
        else:
            print("    (dry-run) pass --delete to remove them.")
    else:
        print("    No duplicates found.")

    return exact_count, near_count


def cross_check_staged(cls: str, threshold: int = 8, delete: bool = False):
    """Check staged folder against main folder; report/delete staged images that are already in main."""
    main_dir   = BASE_DIR / cls
    staged_dir = BASE_DIR / STAGED[cls]

    if not main_dir.exists() or not staged_dir.exists():
        print(f"  {cls}: main or staged folder missing, skipping")
        return 0

    main_files   = [f for f in main_dir.iterdir()   if f.suffix.lower() in IMAGE_EXTS]
    staged_files = [f for f in staged_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS]

    if not main_files or not staged_files:
        print(f"  {cls}: no images to compare")
        return 0

    print(f"\n  Cross-checking {cls}: {len(staged_files)} staged vs {len(main_files)} main ...")

    # Build MD5 set from main
    main_md5s = set()
    for f in tqdm(main_files, desc="    MD5 (main)", leave=False):
        main_md5s.add(md5(f))

    # Build pHash list from main
    main_hashes: list[imagehash.ImageHash] = []
    for f in tqdm(main_files, desc="    pHash (main)", leave=False):
        try:
            main_hashes.append(phash(f))
        except Exception:
            pass

    dupes: list[Path] = []
    for f in tqdm(staged_files, desc="    checking staged", leave=False):
        # Exact match
        if md5(f) in main_md5s:
            dupes.append(f)
            continue
        # Near match
        try:
            h = phash(f)
            if any(h - mh <= threshold for mh in main_hashes):
                dupes.append(f)
        except Exception:
            pass

    if dupes:
        print(f"    Found {len(dupes)} staged image(s) already in main dataset:")
        for p in dupes:
            print(f"      - {p.name}")
        if delete:
            for p in dupes:
                p.unlink(missing_ok=True)
            print(f"    Deleted {len(dupes)} staged duplicates.")
        else:
            print("    (dry-run) pass --delete to remove them from staged/.")
    else:
        print(f"    No overlap found — all staged images are unique.")

    return len(dupes)


def cross_check_synth_vs_main(threshold: int = 8, delete: bool = False) -> int:
    """Cross-check dataset/synthesized/ against all three main dataset classes."""
    synth_dir = BASE_DIR / "synthesized"
    if not synth_dir.exists():
        print("  dataset/synthesized/ does not exist — run src/synthesize.py first")
        return 0

    synth_files = [f for f in synth_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS]
    if not synth_files:
        print("  dataset/synthesized/ is empty")
        return 0

    # Build MD5 + pHash index from ALL main dataset classes
    print(f"  Building index from main dataset ({', '.join(CLASSES)})...")
    main_md5s: set[str] = set()
    main_hashes: list[imagehash.ImageHash] = []
    for cls in CLASSES:
        cls_dir = BASE_DIR / cls
        if not cls_dir.exists():
            continue
        cls_files = [f for f in cls_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS]
        for f in tqdm(cls_files, desc=f"    {cls}/", leave=False):
            main_md5s.add(md5(f))
            try:
                main_hashes.append(phash(f))
            except Exception:
                pass

    print(f"  Checking {len(synth_files)} synthesized images against {len(main_md5s)} main images...")
    dupes: list[Path] = []
    for f in tqdm(synth_files, desc="    synth vs main", leave=False):
        if md5(f) in main_md5s:
            dupes.append(f)
            continue
        try:
            h = phash(f)
            if any(h - mh <= threshold for mh in main_hashes):
                dupes.append(f)
        except Exception:
            pass

    if dupes:
        print(f"  Found {len(dupes)} synthesized image(s) that duplicate main dataset images:")
        for p in dupes:
            print(f"    - {p.name}")
        if delete:
            for p in dupes:
                p.unlink(missing_ok=True)
            print(f"  Deleted {len(dupes)} synthesized duplicates.")
        else:
            print("  (dry-run) pass --delete to remove them.")
    else:
        print("  No overlap found — all synthesized images are unique vs main dataset.")

    return len(dupes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--delete",    action="store_true", help="Actually delete duplicates (default: dry-run)")
    parser.add_argument("--staged",    action="store_true", help="Cross-check staged folders against main dataset")
    parser.add_argument("--synth",     action="store_true", help="Check synthesized/ internally + vs main dataset")
    parser.add_argument("--class",     dest="cls", default=None, help="Scan only one class (real/gan/diffusion)")
    parser.add_argument("--threshold", type=int, default=8,  help="pHash distance threshold (default: 8)")
    args = parser.parse_args()

    classes = [args.cls] if args.cls else CLASSES
    mode    = "DELETE" if args.delete else "DRY RUN"

    if args.synth:
        print(f"Synthesized deduplication | {mode} | pHash threshold: {args.threshold}")
        print("\n[1/2] Within synthesized/ scan:")
        scan_class(BASE_DIR / "synthesized", threshold=args.threshold, delete=args.delete)
        print("\n[2/2] Synthesized vs main dataset cross-check:")
        cross_check_synth_vs_main(threshold=args.threshold, delete=args.delete)
    elif args.staged:
        print(f"Staged cross-check | {mode} | pHash threshold: {args.threshold}")
        total = 0
        for cls in classes:
            total += cross_check_staged(cls, threshold=args.threshold, delete=args.delete)
        print(f"\nTotal staged duplicates found: {total}")
    else:
        print(f"Within-class deduplication | {mode} | pHash threshold: {args.threshold}")
        total_exact, total_near = 0, 0
        for cls in classes:
            cls_dir = BASE_DIR / cls
            if not cls_dir.exists():
                print(f"\n  {cls}/ does not exist, skipping")
                continue
            e, n = scan_class(cls_dir, threshold=args.threshold, delete=args.delete)
            total_exact += e
            total_near  += n
        print(f"\nTotal exact duplicates : {total_exact}")
        print(f"Total near-duplicates  : {total_near}")
        if not args.delete and (total_exact + total_near) > 0:
            print("Run with --delete to remove them.")


if __name__ == "__main__":
    main()
