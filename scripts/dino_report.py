"""Verify evaluated DINO runs and export tables and a figure for a run manifest."""

import argparse
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from scripts.dino_dispatch import read_manifest
from src.common import read_json, save_json, sha
from src.datasets import read_source
from src.evaluation.dino import summarize, summarize_repeats
from src.training.dino import CELLS, resolve


def verify_cells(path, cfg, record):
    evaluation = read_json(path / "evaluation/metrics.json")
    targets = dict(CELLS[cfg["source"]])
    if cfg["source"] == "combined":
        targets["G"] = "combined"
    if set(targets) != set(evaluation["cells"]):
        raise ValueError(f"Incomplete evaluation at {path}")
    files = []
    tables = {}
    for cell, target in targets.items():
        file = path / "evaluation" / f"{cell}_predictions.csv"
        table = pd.read_csv(file, dtype={"frame": str}, keep_default_na=False)
        expected = read_source(target, "test")
        expected = expected[expected[cfg["label"]] >= 0].reset_index(drop=True)
        for column in ("sample_id", "dataset", "split", "native", "category", "frame", "group"):
            if not table[column].equals(expected[column]):
                raise ValueError(f"{file}: {column} differs from frozen test rows")
        if not table.y_true.equals(expected[cfg["label"]]):
            raise ValueError(f"{file}: test label mismatch")
        for key, value in {"method": cfg["method"], "training_source": cfg["source"], "seed": cfg["seed"],
                           "config_sha256": record["config_sha256"],
                           "checkpoint_sha256": record["checkpoint_sha256"]}.items():
            if not table[key].eq(value).all():
                raise ValueError(f"{file}: incorrect {key}")
        cols = [f"prob_{i}" for i in range(len(record["classes"]))]
        # Restore the inference dtype so exact ties in AUROC survive a CSV round trip.
        table[cols] = table[cols].astype("float32")
        probs = table[cols].to_numpy()
        if (not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any()
                or not np.allclose(probs.sum(axis=1), 1, atol=1e-6)):
            raise ValueError(f"{file}: invalid class probabilities")
        decisions = table.y_pred.to_numpy()
        if (not pd.api.types.is_integer_dtype(decisions) or (decisions < 0).any()
                or (decisions >= probs.shape[1]).any()
                or not np.array_equal(probs[np.arange(len(probs)), decisions], probs.max(axis=1))):
            raise ValueError(f"{file}: decision disagrees with class probabilities")
        if summarize(table, record["classes"]) != evaluation["cells"][cell]:
            raise ValueError(f"{file}: metrics disagree with predictions")
        tables[cell] = table
        files.append(dict(cell=cell, file=file.name, sha256=sha(file), crops=len(table)))
    if "G" in tables:
        pd.testing.assert_frame_equal(tables["G"], pd.concat([tables["E"], tables["F"]], ignore_index=True))
    else:
        within, cross = targets
        gap = evaluation["cells"][within]["macro_f1"] - evaluation["cells"][cross]["macro_f1"]
        if gap != evaluation["within_minus_cross_macro_f1"]:
            raise ValueError(f"{path}: incorrect paired macro-F1 gap")
    return files, tables, evaluation


def report(manifest, config, root, destination):
    if destination.exists():
        raise FileExistsError(destination)
    digest = sha(config)
    groups = defaultdict(list)
    costs, index, seed_results, summary = [], [], [], []
    predictions, matrices, runs = [], [], []
    provenance, split_hashes = {}, {}
    for source, method, seed_str, colour in read_manifest(manifest, sha(manifest)):
        seed = int(seed_str)
        path = root / digest / f"{source}-{method}-{seed}-{colour}"
        cfg = read_json(path / "config.json")
        settings = read_json(config)
        settings["preprocess"]["colour"] = colour
        if cfg != json.loads(json.dumps(resolve(settings, source, method, seed, False))):
            raise ValueError(f"{path}: resolved configuration differs from manifest")
        record = read_json(path / "run.json")
        if sha(path / "best.pt") != record["checkpoint_sha256"]:
            raise ValueError(f"{path}: selected checkpoint digest mismatch")
        key = dict(source=source, method=method, colour=colour, sampling=cfg["sampling"])
        files, tables, evaluation = verify_cells(path, cfg, record)
        shared = {k: record[k] for k in ("split_lock_sha256", "labels_sha256", "pretrained_sha256",
                                         "model_id", "model_revision", "classes", "precision")}
        shared.update(training_environment=record["environment"],
                      evaluation_environment=evaluation["environment"])
        if provenance and shared != provenance:
            raise ValueError(f"{path}: inconsistent campaign provenance")
        provenance = shared
        for receipt in (record, evaluation):
            for name, fingerprint in receipt["files"].items():
                if split_hashes.setdefault(name, fingerprint) != fingerprint:
                    raise ValueError(f"{path}: inconsistent fingerprint for {name}")
        runs.append(dict(**key, seed=seed, run=path.name, git_sha=record["environment"]["git_sha"],
                         best_epoch=record["best_epoch"], validation_macro_f1=record["best_macro_f1"],
                         train_seconds=record["seconds"], evaluation_seconds=evaluation["seconds"],
                         config_sha256=record["config_sha256"], checkpoint_sha256=record["checkpoint_sha256"]))
        for cell, table in tables.items():
            predictions.append(table.assign(cell=cell))
            counts = evaluation["cells"][cell]["confusion_matrix"]
            for true_class, row in zip(record["classes"], counts):
                matrices.append(dict(**key, seed=seed, cell=cell, true_class=true_class,
                                     **{f"pred_{name}": count for name, count in zip(record["classes"], row)}))
        for receipt in files:
            index.append(dict(**key, seed=seed, run=path.name, config_sha256=record["config_sha256"],
                              checkpoint_sha256=record["checkpoint_sha256"], **receipt))
        groups[(source, method, colour, cfg["sampling"])].append(path)
        for entry in read_json(path / "history.json"):
            costs.append(dict(**key, seed=seed, **{k: v for k, v in entry.items() if k != "validation"},
                              validation_macro_f1=entry.get("validation", {}).get("macro_f1")))
    for (source, method, colour, sampling), paths in groups.items():
        key = dict(source=source, method=method, colour=colour, sampling=sampling)
        aggregate = summarize_repeats(paths)
        if set(aggregate["per_seed"]) != {42, 43, 44}:
            raise ValueError(f"Expected all three paired seeds for {key}")
        for seed, scores in aggregate["per_seed"].items():
            seed_results.extend(dict(**key, seed=seed, metric=k, value=v) for k, v in scores.items())
        summary.extend(dict(**key, metric=k, **values) for k, values in aggregate["summary"].items())

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "report"
        staged.mkdir()
        frame = pd.DataFrame(summary)
        for name, rows in (("runs", runs), ("confusion", matrices), ("seed_metrics", seed_results),
                           ("summary", summary), ("epochs", costs),
                           ("prediction_index", index)):
            pd.DataFrame(rows).to_csv(staged / f"{name}.csv", index=False, lineterminator="\n")
        handoff = staged / "predictions.csv.gz"
        pd.concat(predictions, ignore_index=True).to_csv(
            handoff, index=False, lineterminator="\n", compression={"method": "gzip", "mtime": 0})
        plot_macro_f1(frame, staged / "macro_f1.png")
        save_json(staged / "report.json", dict(config_sha256=digest, manifest_sha256=sha(manifest),
                                               runs=len(runs), cells=len(index),
                                               provenance=provenance, split_sha256=split_hashes,
                                               predictions_sha256=sha(handoff)))
        staged.rename(destination)


def plot_macro_f1(frame, file):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "A": "ISM → ISM", "B": "ISM → PVF-10", "C": "PVF-10 → PVF-10",
        "D": "PVF-10 → ISM", "E": "Combined → ISM", "F": "Combined → PVF-10",
        "G": "Combined → pooled",
    }
    methods = {"probe": ("Linear probe", "#2763a1", "o"),
               "finetune": ("CE fine-tuning", "#b45116", "s"),
               "supcon": ("SupCon", "#087569", "D")}
    rows = frame[frame.metric.str.endswith("/macro_f1")].copy()
    rows["cell"] = rows.metric.str.split("/").str[0]
    cells = sorted(rows.cell.unique())
    settings = list(rows.groupby(["method", "colour", "sampling"], sort=False))
    fig, ax = plt.subplots(figsize=(9, 1.4 + 0.80 * len(cells)), layout="constrained")
    for j in range(1, len(cells), 2):
        ax.axhspan(j - 0.5, j + 0.5, color="#f0f4f8", zorder=0)
    for i, ((method, colour, sampling), values) in enumerate(settings):
        label, color, marker = methods[method]
        if colour != "gray3":
            label += f" ({colour.upper()})"
        if sampling != "proportional":
            label += f" ({sampling})"
        shift = (i - (len(settings) - 1) / 2) * 0.66 / len(settings)
        y = [cells.index(cell) + shift for cell in values.cell]
        ax.errorbar(values["mean"], y, xerr=values.sd, fmt=marker, capsize=3,
                    color=color, label=label)
    ax.set(yticks=range(len(cells)), yticklabels=[f"{c}   {labels[c]}" for c in cells],
           ylim=(len(cells) - 0.5, -0.5), xlabel="Macro-F1 (mean ± sample SD across three seeds)")
    ax.grid(axis="x", color="#dbe2ea")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False)
    fig.savefig(file, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "config", "output-root", "destination"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report(args.manifest, args.config, args.output_root, args.destination)
