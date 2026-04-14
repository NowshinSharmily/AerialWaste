"""
Parallel Ensemble Model
========================
Combines MobileViT-XS and ViT-Tiny-R-S16-P8-224 backbones by concatenating
their feature vectors and passing them through a single fully-connected head.
"""

import torch
import torch.nn as nn
import timm


class ParallelEnsembleModel(nn.Module):
    """
    MobileViT-XS (384-d) + ViT-Tiny-R-S16-P8-224 (192-d)
    → concat (576-d) → Linear → 2 classes
    """

    MOBILEVIT_DIM = 384
    VIT_TINY_DIM  = 192

    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__()
        self.mobilevit = timm.create_model(
            "mobilevit_xs",
            pretrained=pretrained,
            num_classes=0,          # feature extractor only
        )
        self.vit_tiny = timm.create_model(
            "vit_tiny_r_s16_p8_224",
            pretrained=pretrained,
            num_classes=0,
        )
        self.fc1 = nn.Linear(
            self.MOBILEVIT_DIM + self.VIT_TINY_DIM,
            num_classes,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.mobilevit(x)   # (B, 384)
        f2 = self.vit_tiny(x)    # (B, 192)
        return self.fc1(torch.cat([f1, f2], dim=1))  # (B, 2)
