"""
Evaluation script: confusion matrix, per-class accuracy, robustness testing.

Usage:
  # Standard test set evaluation
  python src/evaluate.py --config configs/config_1_baseline.yaml

  # Compare two configs side by side
  python src/evaluate.py --config configs/config_1_baseline.yaml \
                         --compare configs/config_4_both.yaml

  # Robustness evaluation (noise/blur/compression on test set)
  python src/evaluate.py --config configs/config_4_both.yaml --robustness
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.metrics import classification_report, confusion_matrix

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.augment import build_eval_transform
from src.dataset import LABEL_NAMES, make_loader
from src.model import load_checkpoint

CLASS_NAMES = ["real", "gan", "diffusion"]


def select_device() -> torch.device:
    """Return CUDA > MPS > CPU, whichever is available."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model: torch.nn.Module, loader, device: torch.device) -> tuple[list, list]:
    """Run model on loader; return (labels, preds) as plain Python lists."""
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        preds = model(images).argmax(dim=1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.tolist())
    return all_labels, all_preds


def plot_confusion_matrix(
    labels: list,
    preds: list,
    title: str,
    save_path: Path,
    normalize: bool = True,
):
    """Save a normalized confusion matrix PNG to save_path."""
    cm = confusion_matrix(labels, preds)
    if normalize:
        cm_display = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    else:
        cm_display = cm

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_display, interpolation="nearest", cmap="Blues", vmin=0, vmax=1 if normalize else None)
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    thresh = cm_display.max() / 2.0
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            val = f"{cm_display[i,j]:.2f}" if normalize else str(cm[i, j])
            ax.text(j, i, val, ha="center", va="center",
                    color="white" if cm_display[i, j] > thresh else "black")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


def plot_side_by_side(
    labels_a: list, preds_a: list, title_a: str,
    labels_b: list, preds_b: list, title_b: str,
    save_path: Path,
):
    """Save a 1×2 side-by-side confusion matrix comparison PNG."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, labels, preds, title in zip(
        axes,
        [labels_a, labels_b],
        [preds_a, preds_b],
        [title_a, title_b],
    ):
        cm = confusion_matrix(labels, preds).astype(float)
        cm /= cm.sum(axis=1, keepdims=True)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        plt.colorbar(im, ax=ax)
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_yticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
        ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title)
        thresh = cm.max() / 2.0
        for i in range(len(CLASS_NAMES)):
            for j in range(len(CLASS_NAMES)):
                ax.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")
    fig.suptitle("Confusion Matrix Comparison", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ── Robustness transforms ──────────────────────────────────────────────────────

def _robustness_loaders(test_csv: str, image_size: int = 224) -> dict:
    """Return a dict of {perturbation_name: DataLoader} for robustness eval."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    from src.augment import AlbumentationsWrapper, IMAGENET_MEAN, IMAGENET_STD
    from src.dataset import FaceDataset
    from torch.utils.data import DataLoader

    def make(extra_aug):
        aug = A.Compose([
            A.Resize(image_size, image_size),
            extra_aug,
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
        ds = FaceDataset(test_csv, transform=AlbumentationsWrapper(aug), image_size=image_size)
        return DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)

    return {
        "clean": make(A.NoOp()),
        "gaussian_noise": make(A.GaussNoise(std_range=(0.05, 0.15), p=1.0)),
        "gaussian_blur": make(A.GaussianBlur(blur_limit=(9, 15), p=1.0)),
        "jpeg_compression": make(A.ImageCompression(quality_range=(20, 40), p=1.0)),
        "brightness_shift": make(A.ColorJitter(brightness=0.5, contrast=0, saturation=0, hue=0, p=1.0)),
    }


def run_robustness(model, cfg: dict, output_dir: Path, device: torch.device):
    """Evaluate model under 5 perturbations; save robustness.json, robustness_per_class.json, robustness.png."""
    print("\n  Running robustness evaluation...")
    loaders = _robustness_loaders(cfg["test_csv"], cfg.get("image_size", 224))
    results = {}
    per_class_results = {}
    for name, loader in loaders.items():
        labels, preds = predict(model, loader, device)
        acc = sum(p == l for p, l in zip(preds, labels)) / len(labels)
        results[name] = round(acc, 4)
        # Per-class accuracy
        class_acc = {}
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            cls_labels = [l for l in labels if l == cls_idx]
            cls_preds  = [p for p, l in zip(preds, labels) if l == cls_idx]
            class_acc[cls_name] = round(sum(p == l for p, l in zip(cls_preds, cls_labels)) / len(cls_labels), 4) if cls_labels else 0.0
        per_class_results[name] = class_acc
        print(f"    {name:<20}: acc={acc:.4f}  (real={class_acc['real']:.3f}  gan={class_acc['gan']:.3f}  diff={class_acc['diffusion']:.3f})")

    # Bar chart
    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(results.keys())
    accs = [results[n] for n in names]
    bars = ax.bar(names, accs, color=["steelblue" if n == "clean" else "coral" for n in names])
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Robustness: {cfg.get('experiment', '')}")
    ax.set_ylim(0, 1.05)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{acc:.3f}", ha="center", va="bottom", fontsize=9)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_dir / "robustness.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_dir}/robustness.png")

    with open(output_dir / "robustness.json", "w") as f:
        json.dump(results, f, indent=2)

    with open(output_dir / "robustness_per_class.json", "w") as f:
        json.dump(per_class_results, f, indent=2)
    print(f"  Saved: {output_dir}/robustness_per_class.json")


def evaluate_config(cfg: dict, device: torch.device, do_robustness: bool = False):
    """Load best checkpoint for cfg, run test set eval, optionally run robustness; return (labels, preds)."""
    output_dir = Path(cfg["output_dir"])
    ckpt_path = output_dir / "checkpoints" / "best.pt"

    if not ckpt_path.exists():
        print(f"  ERROR: Checkpoint not found at {ckpt_path}")
        print("  Run training first: python src/train.py --config <config>")
        return None, None

    model, _ = load_checkpoint(str(ckpt_path), device=device)

    eval_transform = build_eval_transform(cfg.get("image_size", 224))
    test_loader = make_loader(
        cfg["test_csv"],
        transform=eval_transform,
        batch_size=32,
        shuffle=False,
        num_workers=2,
        image_size=cfg.get("image_size", 224),
    )

    labels, preds = predict(model, test_loader, device)
    acc = sum(p == l for p, l in zip(preds, labels)) / len(labels)
    print(f"\n  Test accuracy: {acc:.4f}")
    print(f"\n{classification_report(labels, preds, target_names=CLASS_NAMES, zero_division=0)}")

    report_dict = classification_report(
        labels, preds, target_names=CLASS_NAMES, zero_division=0, output_dict=True
    )
    test_metrics = {
        "accuracy": round(float(acc), 4),
        "classification_report": {
            k: ({kk: float(vv) for kk, vv in v.items()} if isinstance(v, dict) else float(v))
            for k, v in report_dict.items()
        },
    }
    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)
    print(f"  Saved: {output_dir}/test_metrics.json")

    title = cfg.get("experiment", output_dir.name)
    plot_confusion_matrix(labels, preds, f"Confusion Matrix: {title}",
                          output_dir / "confusion_matrix.png")

    if do_robustness:
        run_robustness(model, cfg, output_dir, device)

    return labels, preds


def main():
    """Parse --config / --compare / --robustness and run evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate AI Image Detector")
    parser.add_argument("--config", required=True, help="Primary config YAML")
    parser.add_argument("--compare", default=None, help="Second config YAML for side-by-side comparison")
    parser.add_argument("--robustness", action="store_true", help="Run robustness evaluation")
    args = parser.parse_args()

    device = select_device()
    print(f"  Device: {device}")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    print(f"\n  Evaluating: {cfg.get('experiment', args.config)}")
    labels_a, preds_a = evaluate_config(cfg, device, do_robustness=args.robustness)

    if args.compare:
        with open(args.compare) as f:
            cfg_b = yaml.safe_load(f)
        print(f"\n  Evaluating: {cfg_b.get('experiment', args.compare)}")
        labels_b, preds_b = evaluate_config(cfg_b, device)

        if labels_a and labels_b:
            # Side-by-side plot saved into the first config's output dir
            out_a = Path(cfg["output_dir"])
            plot_side_by_side(
                labels_a, preds_a, cfg.get("experiment", "Config A"),
                labels_b, preds_b, cfg_b.get("experiment", "Config B"),
                out_a / "confusion_matrix_comparison.png",
            )


if __name__ == "__main__":
    main()
