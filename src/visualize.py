"""
Dataset and augmentation visualizations for the report and video.

Run ONCE before training (or any time after splits exist):
    python src/visualize.py

Generates in outputs/:
    dataset_samples.png         6 sample images per class (real / gan / diffusion)
    augmentation_examples.png   1 original + 5 augmented versions per class
    dataset_stats.png           bar chart of train/val/test class distribution
"""

import sys
from pathlib import Path

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.dataset import FaceDataset

CLASS_NAMES = ["real", "gan", "diffusion"]
OUTPUT_DIR = Path("outputs")

_cascade = None


def _get_cascade():
    """Return the lazily-loaded OpenCV Haar cascade classifier (singleton)."""
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    return _cascade


def _diffusion_face_crop(img_path: str, size: int = 224) -> np.ndarray:
    """
    Diffusion images (SFHQ) are portrait shots with body visible.
    Detect the face and crop to it so framing matches real/GAN tight crops.
    Falls back to a center-horizontal top-biased square if no face detected.
    """
    pil_img = Image.open(img_path).convert("RGB")
    arr = np.array(pil_img)
    h, w = arr.shape[:2]

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    faces = _get_cascade().detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30)
    )

    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        pad = int(max(fw, fh) * 0.5)
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(w, x + fw + pad), min(h, y + fh + pad)
        side = max(x2 - x1, y2 - y1)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)
        x2 = min(w, x1 + side)
        y2 = min(h, y1 + side)
        arr = arr[y1:y2, x1:x2]
    else:
        side = min(h, w)
        x1 = (w - side) // 2
        arr = arr[:side, x1:x1 + side]

    return np.array(Image.fromarray(arr).resize((size, size)))


def _load_image(img_path: str, class_name: str, size: int = 224) -> np.ndarray:
    """Load image; apply face-crop only for diffusion (body framing issue)."""
    if class_name == "diffusion":
        return _diffusion_face_crop(img_path, size)
    return np.array(Image.open(img_path).convert("RGB").resize((size, size)))


def _samples_per_class(csv_path: str, n: int = 6) -> dict:
    """Return up to n image paths per class from the given CSV split."""
    ds = FaceDataset(csv_path, image_size=224)
    result = {name: [] for name in CLASS_NAMES}
    for img_path, label in ds.samples:
        name = CLASS_NAMES[label]
        if len(result[name]) < n:
            result[name].append(img_path)
        if all(len(v) == n for v in result.values()):
            break
    return result


def save_dataset_samples():
    """6 examples per class from the test set, in a 3×6 grid."""
    samples = _samples_per_class("splits/test.csv", n=6)

    fig, axes = plt.subplots(3, 6, figsize=(18, 9))
    for row, class_name in enumerate(CLASS_NAMES):
        for col, img_path in enumerate(samples[class_name]):
            img = _load_image(img_path, class_name)
            axes[row][col].imshow(img)
            axes[row][col].axis("off")
            if col == 0:
                axes[row][col].set_title(class_name.upper(), fontsize=13,
                                         fontweight="bold", color="navy", pad=8)

    fig.suptitle("Dataset Samples: Real / GAN / Diffusion Faces", fontsize=15)
    fig.tight_layout()
    out = OUTPUT_DIR / "dataset_samples.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def save_augmentation_examples():
    """1 original image + 5 different random augmentations, for each class."""
    samples = _samples_per_class("splits/train.csv", n=1)

    display_aug = A.Compose([
        A.Resize(int(224 * 1.1), int(224 * 1.1)),
        A.RandomCrop(224, 224),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.5),
        A.Rotate(limit=15, p=0.5),
        A.GaussianBlur(blur_limit=(3, 7), p=0.2),
        A.ImageCompression(quality_range=(65, 95), p=0.25),
        A.GaussNoise(std_range=(0.02, 0.06), p=0.2),
    ])

    fig, axes = plt.subplots(3, 6, figsize=(18, 9))
    col_titles = ["Original", "Aug 1", "Aug 2", "Aug 3", "Aug 4", "Aug 5"]

    for row, class_name in enumerate(CLASS_NAMES):
        orig = _load_image(samples[class_name][0], class_name)

        for col in range(6):
            if col == 0:
                axes[row][col].imshow(orig)
                border_color = "green"
            else:
                aug_img = display_aug(image=orig)["image"]
                axes[row][col].imshow(aug_img)
                border_color = "coral"

            axes[row][col].axis("off")
            if row == 0:
                axes[row][col].set_title(col_titles[col], fontsize=11,
                                         color="green" if col == 0 else "coral",
                                         fontweight="bold")
            if col == 0:
                axes[row][col].set_ylabel(class_name.upper(), fontsize=11,
                                          fontweight="bold", color="navy",
                                          rotation=0, labelpad=55, va="center")

    fig.suptitle("Data Augmentation: Each Epoch the Model Sees a Different Random Variation", fontsize=13)
    fig.tight_layout()
    out = OUTPUT_DIR / "augmentation_examples.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def save_dataset_stats():
    """Bar chart showing class distribution across train / val / test splits."""
    splits = {
        "Train": "splits/train.csv",
        "Val":   "splits/val.csv",
        "Test":  "splits/test.csv",
    }

    counts = {}
    for split_name, csv_path in splits.items():
        ds = FaceDataset(csv_path, image_size=224)
        class_counts = [0, 0, 0]
        for _, label in ds.samples:
            class_counts[label] += 1
        counts[split_name] = class_counts

    x = np.arange(len(CLASS_NAMES))
    width = 0.25
    colors = ["#4CAF50", "#2196F3", "#FF5722"]

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (split_name, class_counts) in enumerate(counts.items()):
        bars = ax.bar(x + i * width, class_counts, width,
                      label=split_name, color=colors[i], alpha=0.85)
        for bar, count in zip(bars, class_counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    str(count), ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x + width)
    ax.set_xticklabels([c.upper() for c in CLASS_NAMES], fontsize=11)
    ax.set_ylabel("Number of Images")
    ax.set_title("Dataset Distribution: Train / Val / Test Splits", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, max(max(v) for v in counts.values()) * 1.2)

    fig.tight_layout()
    out = OUTPUT_DIR / "dataset_stats.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def main():
    """Generate all three dataset visualization PNGs into outputs/."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating dataset visualizations...")
    save_dataset_samples()
    save_augmentation_examples()
    save_dataset_stats()
    print("Done. See outputs/ for all images.")


if __name__ == "__main__":
    main()
