"""DINOv2 ViT-S/14 with local, fingerprinted pretrained weights."""

from pathlib import Path

import timm
import torch
from safetensors.torch import load_file
from timm.layers import resample_abs_pos_embed
from torch import nn

from src.common import sha


MODEL_ID = "vit_small_patch14_dinov2.lvd142m"
REVISION = "bdc84086a163e3e7e6745d534c5f44c97dd493ef"
WEIGHTS_SHA256 = "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"
FEATURE_DIM = 384


def architecture(size: int) -> nn.Module:
    if size < 14 or size % 14:
        raise ValueError("DINO image size must be a positive multiple of 14")
    backbone = timm.create_model(MODEL_ID, pretrained=False, num_classes=0,
                                 global_pool="token", img_size=size)
    if backbone.num_features != FEATURE_DIM or backbone.num_prefix_tokens != 1:
        raise ValueError("Unexpected DINOv2 architecture")
    return backbone


def load_backbone(weights: Path, size: int) -> nn.Module:
    if sha(weights) != WEIGHTS_SHA256:
        raise ValueError("Incorrect DINOv2 safetensors SHA-256")
    backbone = architecture(size)
    state = load_file(str(weights), device="cpu")
    position = state["pos_embed"]
    if position.shape != (1, 37 * 37 + 1, FEATURE_DIM):
        raise ValueError("Unexpected positional embedding in pretrained checkpoint")
    state["pos_embed"] = resample_abs_pos_embed(
        position, new_size=backbone.patch_embed.grid_size, old_size=(37, 37),
        num_prefix_tokens=1, interpolation="bicubic", antialias=True,
    )
    if not torch.equal(position[:, :1], state["pos_embed"][:, :1]):
        raise ValueError("Resizing changed the pretrained CLS position")
    backbone.load_state_dict(state, strict=True)
    return backbone


class DinoClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, classes: int, frozen: bool):
        super().__init__()
        self.backbone = backbone.requires_grad_(not frozen)
        self.head = nn.Linear(backbone.num_features, classes)
        self.frozen = frozen
        self.train()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(images))
