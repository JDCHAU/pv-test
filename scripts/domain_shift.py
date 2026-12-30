"""Write the ISM vs PVF-10 domain-shift tables and figures to docs/domain_shift.

Usage: python -m scripts.domain_shift
Requires the original images in data/raw or PV_RAW_DIR (see scripts/fetch.py).
"""

import os

import numpy as np
import pandas as pd

from src.common import ROOT
from src.datasets import domain_shift as ds_
from src.datasets.labels import COARSE_NAMES, MASKED
from src.datasets.paths import image_path
from src.datasets.preprocess import load_image, preset

OUT = ROOT / "docs/domain_shift"
COLOUR = {"ism": "#2a78d6", "pvf": "#eb6834"}
NAME = {"ism": "ISM", "pvf": "PVF-10"}
INK, MUTED, SURFACE = "#1f1f1e", "#6b6a63", "#fcfcfb"


def style(plt) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e4e3de",
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "font.size": 9,
            "legend.frameon": False,
        }
    )


def fig_resolution(plt, m: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    pvf = m[m.dataset == "pvf"].groupby(["width", "height"]).size().reset_index(name="n")
    ax.scatter(pvf.width, pvf.height, s=10, c=COLOUR["pvf"], alpha=0.5, edgecolors="none",
               label=f"PVF-10: {len(pvf):,} distinct sizes ({pvf.n.sum():,} crops)")
    n_ism = int((m.dataset == "ism").sum())
    ax.scatter([24], [40], s=70, marker="s", c=COLOUR["ism"], edgecolors=SURFACE, linewidths=2,
               zorder=3, label=f"ISM: one size, 24 × 40 ({n_ism:,} crops)")
    ax.plot([20, 224], [20, 224], color=MUTED, lw=0.8, ls="--", zorder=0)
    ax.text(150, 165, "square", color=MUTED, fontsize=7.5, rotation=38)
    ticks = [20, 30, 50, 100, 200]
    ax.set(xscale="log", yscale="log", xlim=(17, 240), ylim=(17, 240),
           xlabel="Native width (px)", ylabel="Native height (px)")
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_title("Native crop size (frozen splits)", loc="left", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "resolution.png", dpi=150)
    plt.close(fig)


def fig_intensity(plt, m: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=False)
    ranges = {"gray_mean_fg": np.linspace(0, 1, 41), "gray_std_fg": np.linspace(0, 0.3, 41)}
    for ax, col, title in (
        (axes[0], "gray_mean_fg", "Mean gray level per crop"),
        (axes[1], "gray_std_fg", "Gray-level contrast (SD) per crop"),
    ):
        for ds in ("ism", "pvf"):
            v = m.loc[m.dataset == ds, col]
            ax.hist(v, bins=ranges[col], density=True, histtype="step", lw=2, color=COLOUR[ds], label=NAME[ds])
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("Gray level, 0 = black, 1 = white" if col == "gray_mean_fg" else "Standard deviation of gray level")
        ax.set_ylabel("Density")
    axes[0].legend()
    fig.text(0.01, 0.01, "Foreground pixels only (black fill excluded). PVF-10 converted with ITU-R 601-2 luminance.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "intensity.png", dpi=150)
    plt.close(fig)


def fig_classes(plt, coarse: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.2))
    y = np.arange(len(coarse))
    h = 0.38
    for k, ds in enumerate(("ism", "pvf")):
        vals = coarse[f"{ds}_share"].to_numpy()
        ax.barh(y + (k - 0.5) * h, vals, height=h - 0.04, color=COLOUR[ds], label=NAME[ds])
        for yi, v in zip(y, vals):
            ax.text(v + 0.006, yi + (k - 0.5) * h, f"{v:.0%}", va="center", fontsize=7.5, color=MUTED)
    ax.set_yticks(y, coarse.coarse)
    ax.invert_yaxis()
    ax.set_xlabel("Share of crops in the frozen splits")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Shared anomaly groups", loc="left", fontsize=10)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "classes.png", dpi=150)
    plt.close(fig)


def fig_examples(plt, rows: pd.DataFrame, per_group: int = 3) -> None:
    """Test-split examples per coarse group: PVF false colour, PVF gray, ISM."""
    rng = np.random.RandomState(0)
    groups = [*COARSE_NAMES]
    panels = [("pvf", "default", "PVF-10 false colour"), ("pvf", "gray3", "PVF-10 gray"), ("ism", "gray3", "ISM")]
    fig, axes = plt.subplots(len(panels), len(groups) * per_group, figsize=(1.0 * len(groups) * per_group, 3.6))
    picks = {}
    for ds in ("pvf", "ism"):
        test = rows[(rows.dataset == ds) & (rows.split == "test") & (rows.coarse != MASKED)]
        for i, g in enumerate(groups):
            cand = test[test.coarse == i].path.tolist()
            picks[ds, i] = list(rng.choice(cand, min(per_group, len(cand)), replace=False))
    for r, (ds, name, label) in enumerate(panels):
        cfg = preset(name, size=112)
        for i in range(len(groups)):
            for j in range(per_group):
                ax = axes[r, i * per_group + j]
                ax.set_axis_off()
                if j < len(picks[ds, i]):
                    ax.imshow(load_image(image_path(picks[ds, i][j]), cfg).transpose(1, 2, 0))
                if r == 0 and j == 1:
                    ax.set_title(groups[i], fontsize=9)
        axes[r, 0].text(-0.15, 0.5, label, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=8.5)
    fig.subplots_adjust(left=0.12, right=0.995, top=0.9, bottom=0.01, wspace=0.05, hspace=0.08)
    fig.savefig(OUT / "examples.png", dpi=130)
    plt.close(fig)


def md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def main() -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    rows = ds_.frozen_rows()
    m = ds_.measure(rows)
    tables = {
        "resolution": ds_.resolution_table(m),
        "encoding": ds_.encoding_table(m),
        "intensity_by_class": ds_.intensity_by_class(m),
        "binary_by_split": ds_.binary_table(rows),
        "native_classes": ds_.class_table(rows),
        "coarse_groups": ds_.coarse_table(rows),
    }
    for name, t in tables.items():
        t.to_csv(OUT / f"{name}.csv", index=False)
    with open(OUT / "tables.md", "w", encoding="utf-8") as f:
        f.write("# Domain-shift tables\n\nGenerated by `python -m scripts.domain_shift` "
                "from the frozen splits. Quantiles are min / p5 / median / p95 / max.\n")
        for name, t in tables.items():
            f.write(f"\n## {name.replace('_', ' ').capitalize()}\n\n{md(t)}\n")
    style(plt)
    fig_resolution(plt, m)
    fig_intensity(plt, m)
    fig_classes(plt, tables["coarse_groups"])
    fig_examples(plt, rows)
    for name, t in tables.items():
        print(f"\n{name}\n{t.to_string(index=False)}")


if __name__ == "__main__":
    main()
