"""
ResNet-50 fine-tuning for 3-class AI-image detection.

Architecture:
  ResNet-50 (ImageNet pretrained)
  ├── layers 1-2: FROZEN
  ├── layer3: UNFROZEN (fine-tuned at lr_layer3, 1e-6)
  ├── layer4: UNFROZEN (fine-tuned at lr_backbone, 1e-5)
  └── FC head replaced: 2048 → Dropout → 512 → ReLU → Dropout → 3 (trained at lr_head, 1e-4)

Returns model and optimizer with three differential learning rate groups.
"""

import torch
import torch.nn as nn
from torchvision import models


class AIImageDetector(nn.Module):
    """ResNet-50 with frozen stem/layer1-2 and a custom 3-class classification head."""

    def __init__(self, num_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

        # Freeze layers 1-2; layer3 and layer4 unfrozen via optimizer param groups
        for name, param in backbone.named_parameters():
            if not (name.startswith("layer3") or name.startswith("layer4")):
                param.requires_grad = False

        self.features = nn.Sequential(
            backbone.conv1,   # 0
            backbone.bn1,     # 1
            backbone.relu,    # 2
            backbone.maxpool, # 3
            backbone.layer1,  # 4
            backbone.layer2,  # 5
            backbone.layer3,  # 6  unfrozen
            backbone.layer4,  # 7  unfrozen
        )
        self.pool = backbone.avgpool  # global average pool → (B, 2048, 1, 1)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: features → pool → head → class logits."""
        x = self.features(x)
        x = self.pool(x)
        return self.head(x)


def build_model_and_optimizer(
    num_classes: int = 3,
    lr_head: float = 1e-4,
    lr_backbone: float = 1e-5,
    lr_layer3: float = 1e-6,
    weight_decay: float = 1e-4,
    dropout: float = 0.3,
) -> tuple[AIImageDetector, torch.optim.Optimizer]:
    """Construct model and AdamW optimizer with three differential learning rate groups."""
    model = AIImageDetector(num_classes=num_classes, dropout=dropout)

    # Three param groups: layer3 (lowest lr), layer4 (mid lr), head (highest lr)
    layer3_params = list(model.features[6].parameters())
    layer4_params = list(model.features[7].parameters())
    head_params   = list(model.head.parameters())

    optimizer = torch.optim.AdamW([
        {"params": layer3_params, "lr": lr_layer3},
        {"params": layer4_params, "lr": lr_backbone},
        {"params": head_params,   "lr": lr_head},
    ], weight_decay=weight_decay)

    return model, optimizer


def load_checkpoint(
    path: str,
    num_classes: int = 3,
    device: torch.device | None = None,
) -> tuple[AIImageDetector, dict]:
    """Load a saved best.pt checkpoint; return (model, ckpt_dict)."""
    device = device or torch.device("cpu")
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = AIImageDetector(num_classes=num_classes)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    return model, ckpt
