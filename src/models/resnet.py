"""ImageNet ResNet-34 with explicit trainable stages."""

import torch
from torch import nn
from torchvision.models import ResNet34_Weights, resnet34

from src.common import ROOT

WEIGHTS_HASH = "b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f"


def build(pretrained: bool = True, tune: bool = False) -> nn.Module:
    """Construct a binary model with fixed BatchNorm statistics."""
    torch.hub.set_dir(str(ROOT / ".cache/torch/hub"))
    model = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
    model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, 2)
    if tune:
        model.layer4.requires_grad_(True)
    model.eval()
    return model
