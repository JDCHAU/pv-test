"""Two-view supervised contrastive learning (Khosla et al., 2020)."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def projection_head(features: int, output: int) -> nn.Module:
    return nn.Sequential(nn.Linear(features, features), nn.ReLU(), nn.Linear(features, output))


def supervised_contrastive_loss(views: torch.Tensor, labels: torch.Tensor,
                                temperature: float) -> torch.Tensor:
    """Mean negative log probability over each anchor's non-self positives."""
    if views.ndim != 3 or views.shape[1] != 2 or labels.shape != (views.shape[0],):
        raise ValueError("Expected features [batch, 2, dim] and labels [batch]")
    if len(labels) < 2 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("SupCon requires at least two crops and positive finite temperature")
    with torch.autocast(device_type=views.device.type, enabled=False):
        z = F.normalize(views.flatten(0, 1).float(), dim=-1)
        scores = z @ z.T / temperature
        diagonal = torch.eye(len(z), device=z.device, dtype=torch.bool)
        classes = labels.repeat_interleave(2)
        positive = classes[:, None].eq(classes[None, :]) & ~diagonal
        # Two views guarantee at least the paired view for every anchor.
        normalizer = scores.masked_fill(diagonal, -torch.inf).logsumexp(dim=1)
        positive_mean = scores.masked_fill(~positive, 0).sum(dim=1) / positive.sum(dim=1)
        return (normalizer - positive_mean).mean()
