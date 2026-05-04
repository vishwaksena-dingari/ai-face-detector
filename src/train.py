"""
Training loop for the AI-Generated Image Detector.

Usage:
  python src/train.py --config configs/config_1_baseline.yaml
  python src/train.py --config configs/config_2_augmented.yaml

Outputs to the directory specified in the config (outputs/<experiment>/):
  - checkpoints/best.pt
  - training_curves.png
  - metrics.json
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.augment import build_augmentation_transform, build_eval_transform
from src.dataset import make_loader
from src.model import build_model_and_optimizer


def select_device() -> torch.device:
    """Return CUDA > MPS > CPU, whichever is available."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    phase: str,
) -> tuple[float, float]:
    """Run one epoch; return (avg_loss, accuracy)."""
    is_train = phase == "train"
    model.train(is_train)

    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def plot_curves(history: dict, output_dir: Path):
    """Save a 2-panel loss + accuracy training curve PNG to output_dir."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Train")
    axes[1].plot(epochs, history["val_acc"], label="Val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    experiment = output_dir.name
    fig.suptitle(f"Training curves: {experiment}", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def set_seed(seed: int = 42):
    """Fix random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def train(cfg: dict):
    """Run the full training loop for one config dict; save best checkpoint, curves, and metrics."""
    set_seed(cfg.get("seed", 42))
    device = select_device()
    print(f"  Device: {device}  |  Seed: {cfg.get('seed', 42)}")

    output_dir = Path(cfg["output_dir"])
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=str(output_dir / "tensorboard"))

    # Build transforms
    use_aug = cfg.get("augmentation", False)
    train_transform = build_augmentation_transform(cfg.get("image_size", 224)) if use_aug else None
    eval_transform = build_eval_transform(cfg.get("image_size", 224))

    # Loaders: optionally merge synthesized CSV into training set
    train_csv = cfg["train_csv"]
    if cfg.get("synthesized") and cfg.get("synthesized_csv"):
        import csv, tempfile, os
        synth_csv = cfg["synthesized_csv"]
        merged_rows = []
        for src_csv in (train_csv, synth_csv):
            with open(src_csv, newline="") as f:
                merged_rows.extend(list(csv.DictReader(f)))
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="")
        csv_writer = csv.DictWriter(tmp, fieldnames=["path", "label"])
        csv_writer.writeheader()
        csv_writer.writerows(merged_rows)
        tmp.close()
        train_csv = tmp.name
        print(f"  Training on {len(merged_rows)} images ({cfg['train_csv']} + {synth_csv})")

    train_loader = make_loader(
        train_csv,
        transform=train_transform,
        batch_size=cfg.get("batch_size", 32),
        shuffle=True,
        num_workers=cfg.get("num_workers", 2),
        image_size=cfg.get("image_size", 224),
        drop_last=True,
    )
    val_loader = make_loader(
        cfg["val_csv"],
        transform=eval_transform,
        batch_size=cfg.get("batch_size", 32),
        shuffle=False,
        num_workers=cfg.get("num_workers", 2),
        image_size=cfg.get("image_size", 224),
    )

    model, optimizer = build_model_and_optimizer(
        num_classes=cfg.get("num_classes", 3),
        lr_head=cfg.get("lr_head", 1e-4),
        lr_backbone=cfg.get("lr_backbone", 1e-5),
        lr_layer3=cfg.get("lr_layer3", 1e-6),
        weight_decay=cfg.get("weight_decay", 1e-4),
        dropout=cfg.get("dropout", 0.3),
    )
    model.to(device)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params    = total_params - trainable_params
    print(f"  Model: ResNet-50")
    print(f"    Total params:     {total_params:>12,}")
    print(f"    Trainable params: {trainable_params:>12,}  (layer3 + layer4 + head)")
    print(f"    Frozen params:    {frozen_params:>12,}  (layers 1-2)")

    # Weighted loss to counteract class imbalance (diffusion has fewer images).
    # Weights computed from the actual training CSV so configs 3/4 with
    # synthesized GAN images merged in also get the correct per-class weights.
    import csv as _csv
    from collections import Counter
    with open(train_csv, newline="") as _f:
        _counts = Counter(int(r["label"]) for r in _csv.DictReader(_f))
    _n = sum(_counts.values())
    _c = cfg.get("num_classes", 3)
    class_weights = torch.tensor(
        [_n / (_c * _counts[i]) for i in range(_c)], dtype=torch.float32
    ).to(device)
    print(f"  Class weights: real={class_weights[0]:.3f}  gan={class_weights[1]:.3f}  diffusion={class_weights[2]:.3f}")

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    # T_max = patience + 10 so the cosine schedule completes its full decay cycle
    # over the actual training duration (not the max epochs which early stopping never reaches).
    _t_max = cfg.get("scheduler_t_max", cfg.get("early_stopping_patience", 10) + 10)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=_t_max, eta_min=1e-7
    )

    epochs = cfg.get("epochs", 30)
    patience = cfg.get("early_stopping_patience", 10)
    best_val_acc = 0.0
    best_val_loss = float("inf")
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    print(f"\n  {'Epoch':>6}  {'Train Loss':>10}  {'Train Acc':>9}  {'Val Loss':>8}  {'Val Acc':>7}")
    if patience:
        print(f"  Early stopping: patience={patience} epochs")

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, "train")
        val_loss, val_acc = run_epoch(model, val_loader, criterion, None, device, "val")
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Acc/train", train_acc, epoch)
        writer.add_scalar("Acc/val", val_acc, epoch)

        elapsed = time.time() - t0
        is_best_acc  = val_acc  > best_val_acc
        is_best_loss = val_loss < best_val_loss
        # * = new best val_acc (checkpoint saved)  ↓ = val_loss improved (patience reset)
        best_marker = "  *" if is_best_acc else ("  ↓" if is_best_loss else "")
        print(f"  {epoch:>6}  {train_loss:>10.4f}  {train_acc:>9.4f}  {val_loss:>8.4f}  {val_acc:>7.4f}  ({elapsed:.1f}s){best_marker}")

        if is_best_acc:
            best_val_acc = val_acc
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict(),
                 "val_acc": val_acc, "val_loss": val_loss, "config": cfg},
                ckpt_dir / "best.pt",
            )

        if is_best_acc or is_best_loss:
            if is_best_loss:
                best_val_loss = val_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if patience and epochs_no_improve >= patience:
                print(f"\n  Early stopping at epoch {epoch} — no improvement in val_acc or val_loss for {patience} epochs.")
                break

    writer.close()

    plot_curves(history, output_dir)

    metrics = {
        "best_val_acc": best_val_acc,
        "final_train_acc": history["train_acc"][-1],
        "final_val_acc": history["val_acc"][-1],
        "history": history,
    }
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Clean up temp merged CSV if one was created
    if cfg.get("synthesized") and cfg.get("synthesized_csv") and train_csv != cfg["train_csv"]:
        import os
        try:
            os.unlink(train_csv)
        except OSError:
            pass

    print(f"\n  Training complete. Best val acc: {best_val_acc:.4f}")
    print(f"  Outputs: {output_dir}/")


def main():
    """Parse --config and launch training."""
    parser = argparse.ArgumentParser(description="Train AI Image Detector")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    print(f"Training: {cfg.get('experiment', args.config)}")

    train(cfg)


if __name__ == "__main__":
    main()
