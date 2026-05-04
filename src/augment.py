"""
Augmentation pipeline for Config 2 and Config 4.

Returns an albumentations Compose transform that applies:
  - Horizontal flip
  - Random crop (then resize back to image_size)
  - Color jitter (brightness, contrast, saturation, hue)
  - Random rotation ±15°
  - Gaussian blur (small kernel, low probability)
  - JPEG compression simulation (quality 65-95, p=0.25)
  - Gaussian noise (std 0.02-0.06, p=0.2)

The output is a callable usable as the `transform` argument to FaceDataset.
"""

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_augmentation_transform(image_size: int = 224) -> "AlbumentationsWrapper":
    """Return the full training augmentation pipeline for Configs 2 and 4."""
    aug = A.Compose([
        A.Resize(height=int(image_size * 1.1), width=int(image_size * 1.1)),
        A.RandomCrop(height=image_size, width=image_size),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.5),
        A.Rotate(limit=15, p=0.5),
        A.GaussianBlur(blur_limit=(3, 7), p=0.2),
        # Robustness augmentations (tuned for Run 3):
        # Run 2 used p=0.4/quality_lower=50 — too aggressive, cost 2pp clean accuracy.
        # Softer settings: model sees clean images 75% of time (vs 60%), quality floor
        # raised to 65 (matches real social media), noise ceiling halved.
        A.ImageCompression(quality_range=(65, 95), p=0.25),
        A.GaussNoise(std_range=(0.02, 0.06), p=0.2),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
    return AlbumentationsWrapper(aug)


def build_tta_transform(image_size: int = 224) -> "AlbumentationsWrapper":
    """Geometric-only augmentation for test-time augmentation (TTA).
    JPEG compression and Gaussian noise are intentionally excluded — they degrade
    image quality at inference and hurt accuracy rather than helping.
    Only spatial/color invariances that the model genuinely learned are applied.
    """
    aug = A.Compose([
        A.Resize(height=int(image_size * 1.1), width=int(image_size * 1.1)),
        A.RandomCrop(height=image_size, width=image_size),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5),
        A.Rotate(limit=10, p=0.3),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
    return AlbumentationsWrapper(aug)


def build_eval_transform(image_size: int = 224) -> "AlbumentationsWrapper":
    """No-augmentation transform for val/test (identical to dataset.base_transform)."""
    aug = A.Compose([
        A.Resize(height=image_size, width=image_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
    return AlbumentationsWrapper(aug)


class AlbumentationsWrapper:
    """Wraps an albumentations Compose so it accepts PIL Images."""

    def __init__(self, transform: A.Compose):
        self.transform = transform

    def __call__(self, img: Image.Image) -> torch.Tensor:
        arr = np.array(img.convert("RGB"))
        return self.transform(image=arr)["image"]
