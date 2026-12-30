"""Source-only DINO training, validation selection and separate held-out evaluation."""

import math
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from src.common import ROOT, read_json, save_json, sha
from src.datasets import SAMPLING, AugmentConfig, PreprocessConfig, augment, make_loader, to_float
from src.datasets.splits_lock import LOCK_PATH
from src.evaluation.dino import predict, prediction_export, summarize
from src.models import dinov2
from src.training.dino_data import CLASS_NAMES, SOURCES, FrozenCrops
from src.training.protocol import setup
from src.training.supcon import projection_head, supervised_contrastive_loss


METHODS = ("probe", "finetune", "supcon")
CELLS = {"ism": (("A", "ism"), ("B", "pvf")), "pvf": (("C", "pvf"), ("D", "ism")),
         "combined": (("E", "ism"), ("F", "pvf"))}


def resolve(settings, source, method, seed, smoke):
    cfg = dict(settings)
    cfg.setdefault("sampling", "proportional")
    if cfg["sampling"] not in SAMPLING or (cfg["sampling"] == "balanced" and source != "combined"):
        raise ValueError("Balanced sampling requires a combined training source, otherwise use proportional")
    if source not in SOURCES or method not in METHODS or cfg["label"] not in CLASS_NAMES:
        raise ValueError("Unknown training source, method or shared label")
    if cfg["optimizer"] not in ("adamw", "sgd") or cfg["scheduler"] not in ("constant", "cosine"):
        raise ValueError("Choose adamw/sgd and constant/cosine")
    if not 0 <= seed < 2**32:
        raise ValueError("Seed must fit an unsigned 32-bit integer")
    for key in ("batch_size", "epochs", "head_epochs", "projection_dim", "workers"):
        minimum = 0 if key == "workers" else 1
        if type(cfg[key]) is not int or cfg[key] < minimum:
            raise ValueError(f"Invalid {key}")
    for key in ("backbone_lr", "head_lr", "projection_lr", "temperature", "weight_decay"):
        if not math.isfinite(cfg[key]) or cfg[key] < 0 or (key != "weight_decay" and cfg[key] == 0):
            raise ValueError(f"Invalid {key}")
    prep = PreprocessConfig.from_dict(cfg["preprocess"])
    if prep.channels != 3 or prep.size % 14:
        raise ValueError("DINO requires three channels and a multiple-of-14 resolution")
    preprocessing = prep.to_dict()
    if prep.normalize:
        preprocessing["mean"], preprocessing["std"] = prep.stats()
    cfg.update(source=source, method=method, seed=seed, smoke=smoke,
               preprocess=preprocessing, augment=AugmentConfig(**cfg["augment"]).to_dict())
    if smoke:
        cfg.update(epochs=1, head_epochs=1, batch_size=4, workers=0)
    if method == "supcon" and cfg["batch_size"] < 2:
        raise ValueError("SupCon requires batch_size >= 2")
    return cfg


def _optimizer(groups, cfg, epochs):
    optimizer_type = {"adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}[cfg["optimizer"]]
    optimizer = optimizer_type(groups, weight_decay=cfg["weight_decay"])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
                 if cfg["scheduler"] == "cosine" else None)
    return optimizer, scheduler


def _epoch(model, loader, optimizer, prep, aug, device, temperature=None):
    model.train()
    total, count = 0.0, 0
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for raw, labels in loader:
        raw, labels = raw.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        first = to_float(augment(raw, aug), prep)
        if temperature is None:
            loss = nn.functional.cross_entropy(model(first), labels)
        else:
            second = to_float(augment(raw, aug), prep)
            paired = torch.stack((first, second), dim=1)
            embeddings = model(paired.flatten(0, 1)).reshape(len(raw), 2, -1)
            loss = supervised_contrastive_loss(embeddings, labels, temperature)
        if not loss.isfinite():
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        total += float(loss.detach()) * len(raw)
        count += len(raw)
    if not count:
        raise ValueError("Empty training stage")
    seconds = time.perf_counter() - start
    return dict(loss=total / count, training_seconds=seconds, crops=count,
                views=count if temperature is None else 2 * count, crops_per_second=count / seconds,
                peak_training_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)


def _environment(device):
    revision = os.environ.get("PV_GIT_SHA")
    if (ROOT / ".git").exists() and shutil.which("git"):
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        if git.returncode == 0:
            revision = git.stdout.strip()
    if revision and not re.fullmatch(r"[a-fA-F0-9]{40,64}", revision):
        raise ValueError("Expected a full Git revision in PV_GIT_SHA")
    tracked_source = [ROOT / "scripts/dinov2.py", *sorted((ROOT / "src").rglob("*.py"))]
    return dict(git_sha=revision,
                source_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in tracked_source},
                python=platform.python_version(), platform=platform.platform(), device=str(device),
                gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                cuda=torch.version.cuda, hip=torch.version.hip,
                packages={p: version(p) for p in ("torch", "torchvision", "timm", "safetensors",
                                                   "pandas", "numpy", "scikit-learn", "Pillow")})


def train(settings, source, method, seed, weights: Path, output: Path, smoke=False, profile=False):
    cfg = resolve(settings, source, method, seed, smoke)
    if profile:
        if not smoke or settings["batch_size"] < 2:
            raise ValueError("Batch profiling requires a smoke run and at least two crops per batch")
        cfg.update(profile=True, batch_size=settings["batch_size"], workers=settings["workers"])
    prep = PreprocessConfig.from_dict(cfg["preprocess"])
    aug = AugmentConfig(**cfg["augment"])
    names = CLASS_NAMES[cfg["label"]]
    device = setup(cfg)
    start = time.monotonic()
    backbone = dinov2.load_backbone(weights, prep.size).to(device)
    limit = cfg["batch_size"] if profile else (2 if smoke else None)
    training = FrozenCrops(source, "train", prep, cfg["label"], limit)
    validation = FrozenCrops(source, "val", prep, cfg["label"], limit)
    batch = cfg["batch_size"]
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "config.json", cfg)
    history = []
    if method == "supcon":
        if len(training) < 2:
            raise ValueError("SupCon requires two training crops")
        # A singleton tail has no second crop for the contrastive set.
        loader = make_loader(training, batch, train=True, seed=seed, num_workers=cfg["workers"],
                             drop_last=len(training) % batch == 1, sampling=cfg["sampling"])
        projector = projection_head(backbone.num_features, cfg["projection_dim"]).to(device)
        representation = nn.Sequential(backbone, projector)
        opt, schedule = _optimizer([dict(params=backbone.parameters(), lr=cfg["backbone_lr"]),
                                    dict(params=projector.parameters(), lr=cfg["projection_lr"])],
                                   cfg, cfg["epochs"])
        for epoch in range(1, cfg["epochs"] + 1):
            tick = time.monotonic()
            training_stats = _epoch(representation, loader, opt, prep, aug, device, cfg["temperature"])
            history.append(dict(stage="representation", epoch=epoch, **training_stats,
                                seconds=time.monotonic() - tick))
            if schedule:
                schedule.step()
        del representation, projector, opt, schedule, loader

    backbone.zero_grad(set_to_none=True)
    frozen = method != "finetune"
    model = dinov2.DinoClassifier(backbone, len(names), frozen=frozen).to(device)
    groups = [dict(params=model.head.parameters(), lr=cfg["head_lr"])]
    if not frozen:
        groups.append(dict(params=backbone.parameters(), lr=cfg["backbone_lr"]))
    epochs = cfg["head_epochs"] if method == "supcon" else cfg["epochs"]
    opt, schedule = _optimizer(groups, cfg, epochs)
    loader = make_loader(training, batch, train=True, seed=seed, num_workers=cfg["workers"],
                         sampling=cfg["sampling"])
    best_score = -math.inf
    for epoch in range(1, epochs + 1):
        tick = time.monotonic()
        training_stats = _epoch(model, loader, opt, prep, aug, device)
        table = predict(model, validation, prep, batch, cfg["workers"], device)
        scores = summarize(table, names)
        history.append(dict(stage="classification", epoch=epoch, **training_stats, validation=scores,
                            seconds=time.monotonic() - tick))
        if scores["macro_f1"] > best_score:
            best_epoch, best_score = epoch, scores["macro_f1"]
            torch.save(model.state_dict(), output / "best.pt.tmp")
            (output / "best.pt.tmp").replace(output / "best.pt")
            best_table = table
        if schedule:
            schedule.step()
    save_json(output / "history.json", history)
    identity = dict(config_sha256=sha(output / "config.json"), checkpoint_sha256=sha(output / "best.pt"),
                    model_id=dinov2.MODEL_ID, model_revision=dinov2.REVISION, classes=list(names))
    prediction_export(best_table, cfg, identity).to_csv(output / "validation.csv", index=False)
    if smoke:
        replay = _restore_classifier(output, prep, names, device)
        repeated = predict(replay, validation, prep, batch, cfg["workers"], device)
        saved = pd.read_csv(output / "validation.csv")
        prob_cols = [f"prob_{i}" for i in range(len(names))]
        if (saved.sample_id.tolist() != repeated.sample_id.tolist()
                or saved.y_pred.tolist() != repeated.y_pred.tolist()
                or not torch.allclose(torch.tensor(saved[prob_cols].to_numpy(), dtype=torch.float32),
                                      torch.tensor(repeated[prob_cols].to_numpy()), rtol=1e-6, atol=1e-7)):
            raise RuntimeError("Reloaded smoke checkpoint did not reproduce validation predictions")
    save_json(output / "run.json", dict(
        **identity,
        split_lock_sha256=sha(LOCK_PATH), labels_sha256=sha(ROOT / "configs/labels.json"),
        files={**training.hashes, **validation.hashes},
        train_count=len(training), validation_count=len(validation), best_epoch=best_epoch,
        best_macro_f1=best_score, seconds=time.monotonic() - start, environment=_environment(device),
        model_license="Apache-2.0",
        pretrained_sha256=dinov2.WEIGHTS_SHA256, feature_dim=backbone.num_features,
        pooling="CLS", precision="float32", selection="earliest maximum pooled source validation macro-F1",
        decision="argmax logits, first class on tie",
        smoke_validation_replay=True if smoke else None,
    ))


def _restore_classifier(output, prep, names, device):
    model = dinov2.DinoClassifier(dinov2.architecture(prep.size), len(names), frozen=True)
    model.load_state_dict(torch.load(output / "best.pt", map_location="cpu", weights_only=True), strict=True)
    return model.eval().to(device)


def reload_run(output, device):
    record = read_json(output / "run.json")
    for path, key in ((output / "config.json", "config_sha256"), (output / "best.pt", "checkpoint_sha256"),
                      (LOCK_PATH, "split_lock_sha256"), (ROOT / "configs/labels.json", "labels_sha256")):
        if sha(path) != record[key]:
            raise ValueError(f"Run fingerprint mismatch: {path.name}")
    cfg = read_json(output / "config.json")
    if list(CLASS_NAMES[cfg["label"]]) != record["classes"]:
        raise ValueError("Class order differs from selected checkpoint")
    prep = PreprocessConfig.from_dict(cfg["preprocess"])
    return _restore_classifier(output, prep, record["classes"], device), cfg, record


def evaluate(output: Path):
    cfg = read_json(output / "config.json")
    if cfg["smoke"]:
        raise ValueError("Smoke runs are limited to train and validation")
    destination = output / "evaluation"
    if destination.exists():
        raise FileExistsError(destination)
    device = setup(cfg)
    model, cfg, record = reload_run(output, device)
    prep = PreprocessConfig.from_dict(cfg["preprocess"])
    tables, hashes = {}, {}
    start = time.monotonic()
    for cell, target in CELLS[cfg["source"]]:
        data = FrozenCrops(target, "test", prep, cfg["label"])
        tables[cell] = predict(model, data, prep, cfg["batch_size"], cfg["workers"], device)
        hashes.update(data.hashes)
    if cfg["source"] == "combined":
        tables["G"] = pd.concat([tables["E"], tables["F"]], ignore_index=True)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        staged = Path(temp) / "evaluation"
        staged.mkdir()
        results = {}
        for cell, table in tables.items():
            if not table.sample_id.is_unique:
                raise ValueError(f"Duplicate predictions in cell {cell}")
            prediction_export(table, cfg, record).to_csv(staged / f"{cell}_predictions.csv", index=False)
            results[cell] = summarize(table, record["classes"])
        gap = None
        if cfg["source"] != "combined":
            within, external = CELLS[cfg["source"]]
            gap = results[within[0]]["macro_f1"] - results[external[0]]["macro_f1"]
        save_json(staged / "metrics.json", dict(cells=results, files=hashes, classes=record["classes"],
                  within_minus_cross_macro_f1=gap, environment=_environment(device),
                  config_sha256=record["config_sha256"], checkpoint_sha256=record["checkpoint_sha256"],
                  seconds=time.monotonic() - start))
        staged.rename(destination)
