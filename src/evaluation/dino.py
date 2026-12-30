"""Prediction tables and pooled or per-domain metrics for the DINO experiments."""

import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, recall_score, roc_auc_score

from src.common import read_json, sha
from src.datasets import make_loader, to_float
from src.evaluation.metrics import metrics


def prediction_export(table, cfg, record):
    """Make each prediction row independently attributable after CSV exchange."""
    names = record["classes"]
    return table.assign(
        model_id=record["model_id"], model_revision=record["model_revision"],
        method=cfg["method"], training_source=cfg["source"], seed=cfg["seed"],
        colour=cfg["preprocess"]["colour"], sampling=cfg.get("sampling", "proportional"),
        label_mode=cfg["label"], class_order=json.dumps(names, separators=(",", ":")),
        y_true_name=table.y_true.map(dict(enumerate(names))),
        y_pred_name=table.y_pred.map(dict(enumerate(names))),
        config_sha256=record["config_sha256"], checkpoint_sha256=record["checkpoint_sha256"],
    )


@torch.inference_mode()
def predict(model, data, preprocess, batch_size, workers, device):
    model.eval()
    probabilities = []
    decisions = []
    observed = []
    for images, labels in make_loader(data, batch_size=batch_size, num_workers=workers):
        logits = model(to_float(images.to(device), preprocess))
        if not logits.isfinite().all():
            raise FloatingPointError("Non-finite classification logits")
        probabilities.append(logits.softmax(dim=1).cpu())
        decisions.append(logits.argmax(dim=1).cpu())
        observed.append(labels)
    if not observed:
        raise ValueError("Empty evaluation split")
    scores = torch.cat(probabilities).numpy()
    table = data.rows[["sample_id", "dataset", "split", "native", "category", "frame", "group"]].copy()
    table["y_true"] = torch.cat(observed).numpy()
    table["y_pred"] = torch.cat(decisions).numpy()
    for i in range(scores.shape[1]):
        table[f"prob_{i}"] = scores[:, i]
    return table


def summarize(table: pd.DataFrame, names) -> dict:
    target, pred = table.y_true, table.y_pred
    classes = list(range(len(names)))
    if len(names) == 2:
        result = metrics(target.to_numpy(), table.prob_1.to_numpy(), pred.to_numpy())
    else:
        auc = {}
        for i, name in enumerate(names):
            positive = target == i
            auc[name] = (float(roc_auc_score(positive, table[f"prob_{i}"]))
                         if positive.nunique() == 2 else None)
        recalls = recall_score(target, pred, labels=classes, average=None, zero_division=0)
        result = dict(n=len(table), accuracy=float((target == pred).mean()),
                      balanced_accuracy=float(np.mean(recalls[np.isin(classes, target)])),
                      macro_f1=float(f1_score(target, pred, labels=classes, average="macro",
                                              zero_division=0)),
                      recall_by_class={name: float(recalls[i]) if (target == i).any() else None
                                       for i, name in enumerate(names)},
                      auroc_ovr=auc, auroc=None if None in auc.values() else float(np.mean(list(auc.values()))))
    result["confusion_matrix"] = confusion_matrix(target, pred, labels=classes).tolist()
    return result


def summarize_repeats(directories):
    """Summarize one setting across independent seeds, keeping the paired gaps."""
    signature = None
    per_seed = {}
    for path in directories:
        cfg = read_json(path / "config.json")
        record = read_json(path / "run.json")
        evaluation = read_json(path / "evaluation/metrics.json")
        seed = int(cfg.pop("seed"))
        if (cfg["smoke"] or seed in per_seed or sha(path / "config.json") != record["config_sha256"]
                or evaluation["config_sha256"] != record["config_sha256"]
                or evaluation["checkpoint_sha256"] != record["checkpoint_sha256"]):
            raise ValueError("Expected distinct seeds and matching completed benchmark artifacts")
        identity = (cfg, record["split_lock_sha256"], record["labels_sha256"],
                    record["pretrained_sha256"], record["classes"], evaluation["files"],
                    record["environment"]["source_sha256"], evaluation["environment"]["source_sha256"])
        if signature is not None and signature != identity:
            raise ValueError("Different settings, source code or evaluation cohorts in seed summary")
        signature = identity
        values = {}
        for cell, scores in evaluation["cells"].items():
            values.update({f"{cell}/{name}": value for name, value in scalar_metrics(scores).items()})
        if evaluation["within_minus_cross_macro_f1"] is not None:
            values["within_minus_cross_macro_f1"] = evaluation["within_minus_cross_macro_f1"]
        per_seed[seed] = values
    if len(per_seed) < 2:
        raise ValueError("At least two independent seeds are needed for a sample SD")
    frame = pd.DataFrame.from_dict(per_seed, orient="index")
    aggregate = {}
    for name in frame:
        values = frame[name].dropna()
        aggregate[name] = dict(n=len(values), mean=float(values.mean()) if len(values) else None,
                               sd=float(values.std(ddof=1)) if len(values) >= 2 else None)
    return dict(per_seed=per_seed, summary=aggregate)


def scalar_metrics(scores):
    """Use consistent class and metric names in seed and campaign reports."""
    result = {k: scores[k] for k in ("accuracy", "macro_f1", "balanced_accuracy", "auroc",
                                      "healthy_recall") if k in scores}
    if "recall" in scores:
        result["anomaly_recall"] = scores["recall"]
    result.update({f"{k}_recall": v for k, v in scores.get("recall_by_class", {}).items()})
    result.update({f"{k}_auroc_ovr": v for k, v in scores.get("auroc_ovr", {}).items()})
    return result
