"""Render result tables, figures and the presentation summary from measured outputs."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.common import RESULTS, ROOT, STATS, read_json
from src.datasets.report import save_figure

ORDER = ["A", "B", "C", "D", "FT_A", "FT_B"]


def run_figures(run: str, result: dict) -> None:
    """Draw an annotated matrix and seeded examples of correct and wrong decisions."""
    m = result["model"]
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues", vmin=0)
    for (i, j), value in np.ndenumerate(cm):
        ax.text(
            j,
            i,
            str(value),
            ha="center",
            va="center",
            fontsize=16,
            color="white" if value > cm.max() * 0.55 else "#162738",
        )
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Healthy", "Anomaly"],
        yticklabels=["Healthy", "Anomaly"],
        xlabel="Predicted",
        ylabel="Reference",
        title=f"{run}  |  {result['source'].upper()} → {result['target'].upper()}",
    )
    save_figure(fig, run + "_confusion")
    p = pd.read_csv(RESULTS / f"{run}_predictions.csv")
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.5))
    for ax in axes.flat:
        ax.axis("off")
    for i, correct in enumerate((True, False)):
        pool = p[(p.prediction == p.label) == correct]
        for ax, row in zip(
            axes[i], pool.sample(min(len(pool), 4), random_state=42).itertuples()
        ):
            with Image.open(ROOT / row.path) as im:
                ax.imshow(im.convert("RGB"), interpolation="nearest")
            name = "healthy" if row.prediction == 0 else "anomaly"
            ax.set_title(
                f"{row.cls}\n→ {name}  ({row.anomaly_probability:.2f})", fontsize=9
            )
    fig.suptitle(
        f"{run}  |  Correct (top) and incorrect (bottom)\n"
        "Native label → prediction (anomaly probability)"
    )
    save_figure(fig, run + "_examples")


def report() -> None:
    """Build reports using only completed evaluation and training files."""
    records, gaps, summaries = [], [], {}
    for name in ORDER:
        path = RESULTS / f"{name}_evaluation.json"
        if not path.exists():
            continue
        blob = read_json(path)
        summaries[name] = blob
        for model in ("model", "majority"):
            records.append(
                dict(
                    run=name,
                    model=model,
                    source=blob["source"],
                    target=blob["target"],
                    checkpoint=blob["checkpoint"] if model == "model" else "",
                    training_seconds=blob["training_seconds"]
                    if model == "model"
                    else None,
                    evaluation_seconds=blob["seconds"] if model == "model" else None,
                    **blob[model],
                )
            )
        run_figures(name, blob)
    scores = pd.DataFrame(records)
    scores.to_csv(RESULTS / "results.csv", index=False)
    cols = [
        "run",
        "model",
        "n",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "precision",
        "recall",
        "auroc",
    ]
    table = scores[cols].to_markdown(index=False, floatfmt=".3f")
    for a, b in (("A", "B"), ("C", "D"), ("FT_A", "FT_B")):
        if a in summaries and b in summaries:
            assert summaries[a]["checkpoint"] == summaries[b]["checkpoint"]
            gaps.append(
                dict(
                    pair=a + " minus " + b,
                    **{
                        k: 100 * (summaries[a]["model"][k] - summaries[b]["model"][k])
                        for k in (
                            "accuracy",
                            "balanced_accuracy",
                            "macro_f1",
                            "precision",
                            "recall",
                            "auroc",
                        )
                        if summaries[a]["model"][k] is not None
                        and summaries[b]["model"][k] is not None
                    },
                )
            )
    delta = pd.DataFrame(gaps)
    delta.to_csv(RESULTS / "generalization_gaps.csv", index=False)
    gap_table = delta.to_markdown(index=False, floatfmt=".2f")
    (RESULTS / "RESULTS.md").write_text(
        "# Experiment results\n\n"
        + table
        + "\n\n## Within minus cross, percentage points\n\n"
        + gap_table
        + "\n\nPer-class precision, recall, F1, support, confusion counts, runtime and checkpoint "
        "fingerprints are in results.csv. Times are wall-clock seconds. Frozen training includes "
        "both feature extraction and head optimization.\n",
        encoding="utf-8",
    )
    fig, ax = plt.subplots(figsize=(8, 4.3))
    models = scores[scores.model == "model"].set_index("run")
    models[["balanced_accuracy", "macro_f1", "auroc"]].rename(
        columns={
            "balanced_accuracy": "Balanced accuracy",
            "macro_f1": "Macro-F1",
            "auroc": "AUROC",
        }
    ).plot.bar(ax=ax, color=["#28677a", "#c58246", "#66749b"], rot=0)
    ax.set(
        title="Within-dataset and cross-dataset evaluation",
        ylim=(0, 1.08),
        ylabel="Score",
        xlabel="Experiment (source → target)",
    )
    ax.set_xticklabels(
        [
            f"{k}\n{v.source.replace('ism_ft', 'ism').upper()} → {v.target.upper()}"
            for k, v in models.iterrows()
        ],
        fontsize=8,
    )
    ax.legend(ncol=3, fontsize=8)
    save_figure(fig, "transfer_comparison")
    for src in models.source.unique():
        hist = pd.read_csv(RESULTS / f"{src}_history.csv")
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
        for key, ax in zip(["loss", "macro_f1", "accuracy"], axes):
            for role in ("train", "val"):
                ax.plot(hist.epoch, hist[role + "_" + key], marker="o", label=role)
            ax.set(
                xlabel="Epoch",
                title=key.replace("_", " ").capitalize(),
                xticks=hist.epoch,
            )
            ax.legend()
        fig.suptitle(src.upper() + "  |  Source learning curves")
        save_figure(fig, src + "_learning")
    integrity = pd.read_csv(STATS / "integrity.csv")
    splits = pd.read_csv(STATS / "split_counts.csv")
    evidence = pd.read_csv(STATS / "pvf_frame_evidence.csv")
    dataset = pd.read_csv(STATS / "classes.csv")
    numbers = dataset.groupby(["dataset", "label"]).records.sum().unstack()
    presentation_table = scores[scores.model == "model"][
        [
            "run",
            "source",
            "target",
            "n",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "auroc",
        ]
    ].to_markdown(index=False, floatfmt=".3f")
    notes = [
        "# Cross-dataset generalization for photovoltaic anomaly classification",
        "",
        "## Verified datasets",
        "",
        integrity.to_markdown(index=False),
        "",
        numbers.rename(columns={0: "Healthy", 1: "Anomaly"}).to_markdown(),
        "",
        "ISM metadata contains 20,000 records. Five published class counts differ from "
        "the archive. PVF has three resolutions of the same crop identifiers. We used "
        "its original TIFFs and reconciled class names across official folders. All 20,000 ISM "
        "JPEGs are 24 pixels wide by 40 high and grayscale. All 5,579 PVF originals are "
        "8-bit-per-channel color TIFFs, spanning 1,734 dimensions (20–170 px wide, 26–212 px high).",
        "",
        f"Of {len(evidence)} frame identifiers occurring in both PVF folders, "
        f"{int(evidence.confirmed.sum())} were corroborated. The corrected PVF split keeps "
        f"all 554 official test crops and removes {int(evidence.loc[evidence.confirmed, 'train'].sum()):,} "
        "related crops from the original training pool. See the "
        "[standalone audit](outputs/statistics/DATASET_AUDIT.md) for control comparisons, "
        "pixel evidence, exclusions and the official-to-corrected split comparison.",
        "",
        splits.to_markdown(index=False),
        "",
        "## Preliminary results",
        "",
        presentation_table,
        "",
        "A–D are baselines with a frozen backbone and a trained classification head. "
        "FT_A and FT_B use the separately specified final-stage fine-tuning. Full precision, "
        "recall, class support, majority comparisons, and runtimes are in the "
        "[results table](outputs/results/results.csv).",
        "",
        "## Generalization gaps in percentage points",
        "",
        gap_table,
        "",
        "## Interpretation",
        "",
    ]
    for a, b in (("A", "B"), ("C", "D")):
        if a in summaries and b in summaries:
            first, second = summaries[a]["model"], summaries[b]["model"]
            notes.append(
                f"- {summaries[a]['source'].upper()} training gave macro-F1 "
                f"{first['macro_f1']:.3f} on its own test set and "
                f"{second['macro_f1']:.3f} on {summaries[b]['target'].upper()}. "
                f"On the external set, healthy recall was {second['healthy_recall']:.3f} "
                f"and anomaly recall was {second['recall']:.3f}."
            )
    if "B" in summaries:
        b = summaries["B"]
        notes.append(
            f"- On PVF, the ISM baseline recognized {b['model']['tn']} of "
            f"{b['model']['healthy_n']} healthy panels and {b['model']['tp']} of "
            f"{b['model']['anomaly_n']} anomalies. Its {b['model']['accuracy']:.1%} "
            f"accuracy compares with {b['majority']['accuracy']:.1%} for always predicting "
            "the source majority (anomaly). Balanced accuracy and macro-F1 expose this imbalance."
        )
    if "FT_B" in summaries and "FT_A" in summaries:
        within, transfer = summaries["FT_A"]["model"], summaries["FT_B"]["model"]
        change = 100 * (transfer["macro_f1"] - summaries["B"]["model"]["macro_f1"])
        notes.append(
            f"- Final-stage ISM fine-tuning gave within-dataset macro-F1 "
            f"{within['macro_f1']:.3f} and cross-dataset macro-F1 "
            f"{transfer['macro_f1']:.3f}. The transfer change versus the frozen "
            f"baseline was {change:+.2f} percentage points for this seed."
        )
    notes += [
        "",
        "A transfer gap combines acquisition, image rendering, anomaly taxonomy, "
        "and class-prevalence differences. These experiments cannot isolate their individual "
        "effects. The positive class includes both damage and external conditions. "
        "Source training majorities and fixed argmax decisions were selected independently "
        "of target test outcomes.",
        "",
        "## Limitations and next steps",
        "",
        "- One seed and one held-out cohort per dataset. Source-frame grouping leaves "
        "physical-panel and plant independence unverified. The authors report eight PVF plants.",
        "- ISM supplies low-resolution thermal intensity; PVF provides rendered color. "
        "There is no demonstrated common temperature calibration. A conservative duplicate "
        "screen can miss changes in viewpoint or palette.",
        "- Next, establish an independent site mapping and repeat on grouped seeds. "
        "Use source-only validation to design a prespecified color or anomaly-family ablation.",
        "",
        "## Suggested presentation figures",
        "",
        "1. Show the real class montages side by side to explain the input and label shifts.",
        "2. Show the [official train/test crop pair](outputs/figures/pvf_frame_overlap.png) "
        "alongside the corrected PVF counts.",
        "3. Show [transfer comparison](outputs/figures/transfer_comparison.png), then "
        "the [A confusion matrix](outputs/figures/A_confusion.png) and "
        "[B confusion matrix](outputs/figures/B_confusion.png) for class-specific behavior.",
        "",
        "## Run status",
        "",
    ]
    for name in ORDER:
        notes.append(
            f"- {name} — "
            + (
                "completed"
                if name in summaries
                else "incomplete in this report snapshot; no evaluation artifact available"
            )
        )
    notes += [
        "",
        "Dataset sources: [Raptor Maps ISM](https://github.com/RaptorMaps/InfraredSolarModules) "
        "and [Wang et al., PVF-10](https://doi.org/10.1016/j.apenergy.2024.124187).",
    ]
    (ROOT / "PRESENTATION_SUMMARY.md").write_text(
        "\n".join(notes) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    report()
