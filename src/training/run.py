"""Train and select a checkpoint entirely from one source dataset."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.common import LOCK, PROCESSED, RESULTS, ROOT, read_json, save_json, sha
from src.datasets.loader import loader
from src.evaluation.metrics import metrics
from src.models.resnet import WEIGHTS_HASH, build
from src.training.protocol import config_for, setup


def check_weights() -> None:
    """Verify the actual ImageNet initialization bytes."""
    # Torchvision downloads the weights when the local cache is empty.
    path = ROOT / ".cache/torch/hub/checkpoints/resnet34-b627a593.pth"
    if not path.exists():
        build()
    if sha(path) != WEIGHTS_HASH:
        raise ValueError("Pretrained checkpoint fingerprint mismatch")


def save_checkpoint(path: Path, state: dict) -> None:
    """Publish a complete checkpoint atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def smoke() -> None:
    """Exercise a real training step, validation forward, and checkpoint round trip."""
    cfg = read_json(ROOT / "configs/experiments.json")
    device = setup(cfg)
    check_weights()
    counts = {}
    for source in ("ism", "pvf"):
        for split in ("train", "val"):
            p = PROCESSED / f"{source}_{split}.csv"
            if not p.exists():
                continue
            subset = pd.read_csv(p).groupby("label").head(3)
            images, targets = next(iter(loader(subset, cfg)))
            assert images.shape[1:] == (3, cfg["size"], cfg["size"])
            assert images.dtype == torch.float32 and targets.dtype == torch.int64
            assert set(targets.tolist()) == {0, 1}
            counts[f"{source}_{split}"] = len(subset)
    model = build().to(device)
    train = pd.read_csv(PROCESSED / "ism_train.csv").groupby("label").head(4)
    x, y = next(iter(loader(train, cfg, train=True)))
    x, y = x.to(device), y.to(device)
    initial = {n: t.detach().clone() for n, t in model.state_dict().items()}
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=cfg["lr"])
    output = model(x)
    assert output.shape == (len(y), 2) and torch.isfinite(output).all()
    nn.functional.cross_entropy(output, y).backward()
    assert {n for n, p in model.named_parameters() if p.grad is not None} == {
        "fc.weight",
        "fc.bias",
    }
    optimizer.step()
    changed = {
        n for n, t in model.state_dict().items() if not torch.equal(t, initial[n])
    }
    assert changed == {"fc.weight", "fc.bias"}
    path = ROOT / ".cache/smoke.pth"
    save_checkpoint(path, {"model": model.state_dict()})
    copy = build(pretrained=False).to(device)
    copy.load_state_dict(
        torch.load(path, map_location=device, weights_only=True)["model"]
    )
    with torch.no_grad():
        torch.testing.assert_close(copy(x), model(x), rtol=0, atol=0)
    save_json(
        ROOT / "outputs/smoke.json",
        dict(
            device=str(device),
            samples=counts,
            changed=sorted(changed),
            reload_exact=True,
            pretrained_sha256=WEIGHTS_HASH,
        ),
    )


@torch.no_grad()
def embed(
    model: nn.Module, rows: pd.DataFrame, cfg: dict, device: torch.device, both: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cache original and optionally flipped features with immutable BatchNorm."""
    encoder = nn.Sequential(*list(model.children())[:-1], nn.Flatten(1)).eval()
    original, mirrored, labels = [], [], []
    for x, y in loader(rows, cfg):
        x = x.to(device)
        original.append(encoder(x).cpu())
        if both:
            mirrored.append(encoder(x.flip([-1])).cpu())
        labels.append(y)
    features = torch.cat(original)
    return features, torch.cat(mirrored) if both else features, torch.cat(labels)


def epoch(
    module: nn.Module,
    batches: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> dict:
    """Measure sample-weighted loss and metrics on one pass."""
    labels, scores, decisions = [], [], []
    loss_sum = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            if optimizer:
                optimizer.zero_grad(set_to_none=True)
            logits = module(x)
            loss = nn.functional.cross_entropy(logits, y)
            if optimizer:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(y)
            labels.extend(y.cpu().tolist())
            scores.extend(logits.detach().softmax(1)[:, 1].cpu().tolist())
            decisions.extend(logits.detach().argmax(1).cpu().tolist())
    out = metrics(np.array(labels), np.array(scores), np.array(decisions))
    return dict(
        loss=loss_sum / len(labels), accuracy=out["accuracy"], macro_f1=out["macro_f1"]
    )


def train(source: str) -> None:
    """Select the earliest best source-validation macro-F1 checkpoint."""
    tune = source == "ism_ft"
    dataset = "ism" if tune else source
    paths = [PROCESSED / f"{dataset}_{s}.csv" for s in ("train", "val")]
    cfg = config_for(paths)
    device = setup(cfg)
    train_rows, val_rows = (pd.read_csv(p) for p in paths)
    assert set(train_rows.split) == {"train"} and set(val_rows.split) == {"val"}
    assert set(train_rows.dataset) == set(val_rows.dataset) == {dataset}
    check_weights()
    model = build(tune=tune).to(device)
    checkpoint = ROOT / f"checkpoints/{source}.pth"
    start = time.perf_counter()
    if tune:
        parent = torch.load(
            ROOT / "checkpoints/ism.pth", map_location=device, weights_only=True
        )
        assert parent["lock"] == sha(LOCK)
        model.load_state_dict(parent["model"])
        opt = torch.optim.AdamW(
            [
                {
                    "params": model.layer4.parameters(),
                    "lr": cfg["fine_tune"]["backbone_lr"],
                },
                {"params": model.fc.parameters(), "lr": cfg["fine_tune"]["head_lr"]},
            ],
            weight_decay=cfg["weight_decay"],
        )
        module = model
        training = loader(train_rows, cfg, train=True)
        validation = loader(val_rows, cfg)
    else:
        a, b, y = embed(model, train_rows, cfg, device, True)
        v, _, vy = embed(model, val_rows, cfg, device, False)
        validation = DataLoader(TensorDataset(v, vy), batch_size=cfg["batch"])
        module = model.fc
        opt = torch.optim.AdamW(
            module.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
        )
    best, best_epoch, logs = -1.0, 0, []
    rng = torch.Generator().manual_seed(cfg["seed"])
    total_epochs = cfg["fine_tune"]["epochs"] if tune else cfg["epochs"]
    for i in range(1, total_epochs + 1):
        if not tune:
            flips = torch.rand(len(y), generator=rng) < cfg["seeded_horizontal_flip"]
            x = torch.where(flips[:, None], b, a)
            training = DataLoader(
                TensorDataset(x, y),
                batch_size=cfg["batch"],
                shuffle=True,
                generator=rng,
            )
        tr = epoch(module, training, device, opt)
        va = epoch(module, validation, device, None)
        logs.append(
            dict(
                epoch=i,
                **{"train_" + k: v for k, v in tr.items()},
                **{"val_" + k: v for k, v in va.items()},
            )
        )
        if va["macro_f1"] > best:
            best, best_epoch = va["macro_f1"], i
            save_checkpoint(
                checkpoint,
                dict(
                    model=model.state_dict(),
                    source=source,
                    lock=sha(LOCK),
                    epoch=i,
                    validation_macro_f1=best,
                ),
            )
        print(source, logs[-1], flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(logs).to_csv(RESULTS / f"{source}_history.csv", index=False)
    save_json(
        RESULTS / f"{source}_training.json",
        dict(
            source=source,
            checkpoint=sha(checkpoint),
            seconds=time.perf_counter() - start,
            best_epoch=best_epoch,
            best_macro_f1=best,
            input_manifests=[p.name for p in paths],
            majority=int(train_rows.label.mean() > 0.5),
            implementation="layer4 with fixed BatchNorm"
            if tune
            else "cached original and flipped fp32 embeddings",
            lock=sha(LOCK),
        ),
    )
