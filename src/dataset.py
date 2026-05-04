"""
PyTorch Dataset for the AI-Generated Image Detector.

Reads a CSV with columns: path, label (0=real, 1=gan, 2=diffusion)
Returns (image_tensor, label) tuples.
"""

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

LABEL_NAMES = {0: "real", 1: "gan", 2: "diffusion"}
NUM_CLASSES = 3

# ImageNet normalization (used because backbone is pretrained on ImageNet)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def base_transform(image_size: int = 224) -> transforms.Compose:
    """Return torchvision Compose: Resize → ToTensor → Normalize(ImageNet mean/std)."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class FaceDataset(Dataset):
    """PyTorch Dataset that reads a CSV (path, label) and returns (image_tensor, label) pairs."""

    def __init__(self, csv_path: str | Path, transform=None, image_size: int = 224):
        self.transform = transform or base_transform(image_size)
        self.samples: list[tuple[Path, int]] = []

        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                self.samples.append((Path(row["path"]), int(row["label"])))

    def __len__(self) -> int:
        """Return number of samples."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """Load and transform image at index; return (tensor, label)."""
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        return self.transform(img), label


def make_loader(
    csv_path: str | Path,
    transform=None,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 2,
    image_size: int = 224,
    drop_last: bool = False,
) -> DataLoader:
    """Build a DataLoader from a CSV split file."""
    ds = FaceDataset(csv_path, transform=transform, image_size=image_size)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
        drop_last=drop_last,
    )
