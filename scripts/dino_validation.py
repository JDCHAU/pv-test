"""Export a source-validation curve and per-domain scores from a completed DINO run."""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

from src.common import read_json, sha
from src.datasets import read_source
from src.evaluation.dino import scalar_metrics, summarize


def validation_tables(run):
    cfg = read_json(run / "config.json")
    receipt = read_json(run / "run.json")
    if (cfg["smoke"] or sha(run / "config.json") != receipt["config_sha256"]
            or sha(run / "best.pt") != receipt["checkpoint_sha256"]):
        raise ValueError("Expected a complete source-validation run and its matching configuration")
    labels = cfg["label"]
    expected = read_source(cfg["source"], "val")
    expected = expected[expected[labels] >= 0].reset_index(drop=True)
    rows = pd.read_csv(run / "validation.csv", keep_default_na=False)
    for column in ("sample_id", "dataset", "split"):
        if not rows[column].equals(expected[column]):
            raise ValueError(f"Frozen validation {column} mismatch")
    if not rows.y_true.equals(expected[labels]):
        raise ValueError("Frozen validation labels differ")
    if not all(rows[key].eq(receipt[key]).all() for key in ("config_sha256", "checkpoint_sha256")):
        raise ValueError("Validation predictions differ from the selected run identity")
    epochs = [dict(epoch=h["epoch"], train_loss=h["loss"], val_macro_f1=h["validation"]["macro_f1"])
              for h in read_json(run / "history.json") if h["stage"] == "classification"]
    budget = cfg["head_epochs"] if cfg["method"] == "supcon" else cfg["epochs"]
    if [row["epoch"] for row in epochs] != list(range(1, budget + 1)):
        raise ValueError("Incomplete classifier history")
    curve = pd.DataFrame(epochs)
    best = curve.loc[curve.val_macro_f1.idxmax()]
    names = receipt["classes"]
    if (best.epoch != receipt["best_epoch"] or best.val_macro_f1 != receipt["best_macro_f1"]
            or summarize(rows, names)["macro_f1"] != best.val_macro_f1):
        raise ValueError("Validation predictions and earliest best epoch disagree")
    domains = []
    for domain, group in rows.groupby("dataset", sort=False):
        domains.append(dict(domain=domain, n=len(group), **scalar_metrics(summarize(group, names))))
    return curve, pd.DataFrame(domains), receipt["best_epoch"]


def export(run, destination):
    curve, domains, selected = validation_tables(run)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(6.2, 4.8), sharex=True, layout="constrained")
    for ax, metric, label in zip(axes, ("train_loss", "val_macro_f1"), ("Training CE loss", "Validation macro-F1")):
        ax.plot(curve.epoch, curve[metric], "o-", color="#295477", linewidth=1.5, markersize=4)
        ax.axvline(selected, color="#995a32", linestyle="--", label=f"Selected epoch {selected}")
        ax.set_ylabel(label)
    axes[0].legend()
    axes[1].set_xlabel("Classifier training epoch")
    axes[1].set_xticks(curve.epoch)
    destination.mkdir(parents=True, exist_ok=False)
    curve.to_csv(destination / "curve.csv", index=False)
    domains.to_csv(destination / "domains.csv", index=False)
    fig.savefig(destination / "validation.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.run, args.destination)
