import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from src.training.supcon import projection_head, supervised_contrastive_loss


def test_positive_mask_and_temperature_match_direct_formula():
    torch.manual_seed(42)
    views = torch.randn(3, 2, 4)
    y = torch.tensor([0, 0, 1])
    z = F.normalize(views.flatten(0, 1), dim=1)
    terms = []
    for i, vector in enumerate(z):
        others = [j for j in range(len(z)) if j != i]
        positives = [j for j in others if y[i // 2] == y[j // 2]]
        weights = {j: math.exp(float(vector @ z[j]) / 0.3) for j in others}
        terms.append(-sum(math.log(weights[j] / sum(weights.values())) for j in positives) / len(positives))
    actual = supervised_contrastive_loss(views, y, 0.3)
    assert actual.item() == pytest.approx(sum(terms) / len(terms), abs=1e-6)
    perm = [2, 0, 1]
    assert torch.allclose(actual, supervised_contrastive_loss(views[perm].flip(1), y[perm], 0.3))


def test_degenerate_cases_and_fp32():
    features = torch.ones(3, 2, 4, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = supervised_contrastive_loss(features, torch.zeros(3), 0.1)
    assert loss.dtype == torch.float32 and loss.item() == pytest.approx(math.log(5))
    with pytest.raises(ValueError):
        supervised_contrastive_loss(features[:1], torch.tensor([1]), 0.1)
    with pytest.raises(ValueError):
        supervised_contrastive_loss(features, torch.zeros(3), 0)


def test_gradients_reach_projection_and_backbone():
    torch.manual_seed(5)
    backbone = nn.Linear(6, 8)
    projection = projection_head(8, 3)
    z = projection(backbone(torch.randn(4, 2, 6)))
    loss = supervised_contrastive_loss(z, torch.tensor([0, 1, 0, 1]), 0.07)
    loss.backward()
    for module in (backbone, projection):
        gradients = [p.grad for p in module.parameters()]
        assert all(g is not None and g.isfinite().all() for g in gradients)
        assert sum(g.abs().sum() for g in gradients) > 0
