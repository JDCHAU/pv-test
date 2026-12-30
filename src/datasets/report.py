"""Standalone dataset verification report and presentation figures."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import numpy as np

import pandas as pd

from PIL import Image


from src.datasets.frames import overlap
from src.common import FIG, RAW, ROOT, STATS, read_json


def save_figure(fig: plt.Figure, name: str) -> None:
    """Save a presentation-resolution figure and release its memory."""

    FIG.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()

    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")

    plt.close(fig)


def frame_example(data: pd.DataFrame, frames: pd.DataFrame) -> str:
    """Draw original train/test crops with identical shared textured pixels."""
    for item in frames.loc[frames.identical_pairs > 0].itertuples():
        rows = data[data.frame == item.frame]
        for _, left in rows[rows.official == "train"].iterrows():
            for _, right in rows[rows.official == "test"].iterrows():
                _, pixels, matched = overlap(left, right)
                if not matched:
                    continue
                fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.6))
                for ax, row in zip(axes, [left, right]):
                    with Image.open(ROOT / row.path) as im:
                        ax.imshow(im.convert("RGB"), interpolation="nearest")
                    ax.axis("off")
                    suffix = row.path.rsplit("_", 1)[-1].split(".")[0]
                    ax.set_title(f"Official {row.official} folder | crop {suffix}")
                fig.suptitle(
                    f"One thermal capture in both official splits\n{item.frame}"
                )
                fig.text(
                    0.5,
                    0.02,
                    f"{pixels:,} shared foreground pixels match exactly.",
                    ha="center",
                    fontsize=11,
                )
                fig.subplots_adjust(bottom=0.12, top=0.8)
                FIG.mkdir(parents=True, exist_ok=True)
                fig.savefig(FIG / "pvf_frame_overlap.png", dpi=300, bbox_inches="tight")
                plt.close(fig)
                return (
                    f"Frame `{item.frame}` supplies a concrete example. Official train "
                    f"and test crops share {pixels:,} identical textured foreground pixels. "
                    "[View the original crop pair](../figures/pvf_frame_overlap.png)."
                )
    return "No cross-folder pair had sufficient matching foreground texture for an example."


def report(data: pd.DataFrame, frames: pd.DataFrame, pairs: pd.DataFrame) -> None:
    """Publish measured counts, integrity, acquisition evidence and split policy."""

    valid = data[data.pixel_sha.notna()]

    sizes = (
        valid.groupby(["dataset", "width", "height", "aspect"]).size().rename("images")
    )

    sizes.to_csv(STATS / "resolutions.csv")

    counts = (
        data.groupby(["dataset", "cls", "label", "category"]).size().rename("records")
    )

    counts.to_csv(STATS / "classes.csv")

    splits = data.groupby(["dataset", "split", "label"]).size().unstack(fill_value=0)

    splits.columns = ["healthy" if col == 0 else "anomaly" for col in splits.columns]

    splits.to_csv(STATS / "split_counts.csv")

    marks = []

    for ds, part in data.groupby("dataset"):
        imgs = part.dropna(subset=["pixel_sha"])

        marks.append(
            dict(
                dataset=ds,
                records=len(part),
                decoded=len(imgs),
                unmapped=int((part.label < 0).sum()),
                classes=part.cls.nunique(),
                extra_byte_copies=int(imgs.file_sha.duplicated().sum()),
                extra_pixel_copies=int(imgs.pixel_sha.duplicated().sum()),
                eligible=int((part.split != "excluded").sum()),
            )
        )

        fig, axes = plt.subplots(
            1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [2, 1]}
        )

        part.cls.value_counts().sort_values().plot.barh(ax=axes[0], color="#256981")

        axes[0].set(xlabel="Original crops", ylabel="", title="Native classes")

        part.label.map({0: "Healthy", 1: "Anomaly"}).value_counts().plot.bar(
            ax=axes[1], color=["#49778c", "#be733d"], rot=0
        )

        axes[1].set(ylabel="Original crops", title="Binary labels")

        fig.suptitle(f"{ds.upper()}  |  Class distribution")

        save_figure(fig, ds + "_classes")

        fig, ax = plt.subplots(figsize=(6, 4.2))

        bins = imgs.groupby(["width", "height"]).size().reset_index(name="count")

        points = ax.scatter(
            bins.width,
            bins.height,
            c=np.log10(bins["count"]),
            s=20 + 16 * np.log10(bins["count"]),
            cmap="viridis",
        )

        fig.colorbar(points, ax=ax, label="log10(number of crops)")

        ax.set(
            title=f"{ds.upper()}  |  Original image resolutions",
            xlabel="Width (pixels)",
            ylabel="Height (pixels)",
        )

        save_figure(fig, ds + "_resolutions")

        fig, axes = plt.subplots(3, 4, figsize=(10, 7))

        for ax in axes.flat:
            ax.axis("off")

        for ax, (name, members) in zip(axes.flat, imgs.groupby("cls")):
            row = members.sort_values("path").iloc[0]

            with Image.open(ROOT / row.path) as im:
                ax.imshow(im.convert("RGB"), interpolation="nearest")

            ax.set_title(name, fontsize=10)

        fig.suptitle(f"{ds.upper()}  |  Original labeled crops")

        save_figure(fig, ds + "_examples")

    enc = valid.groupby(
        ["dataset", "encoding", "mode", "bits", "colored", "palette"]
    ).size()

    enc.rename("images").to_csv(STATS / "encoding.csv")

    checks = pd.DataFrame(marks)

    checks.to_csv(STATS / "integrity.csv", index=False)

    summary = [
        "# Preliminary dataset audit",
        "",
        "Counts below come from the downloaded releases and decoded original crops.",
        "",
        checks.to_markdown(index=False),
        "",
        "## Native and binary labels",
        "",
        counts.reset_index().to_markdown(index=False),
        "",
        "Class 1 means an annotated anomaly. The category column distinguishes damage, "
        "electrical findings, thermal symptoms, and external conditions. A hot region "
        "alone does not establish irreversible damage.",
        "",
        "## Image compatibility",
        "",
        enc.rename("images").reset_index().to_markdown(index=False),
        "",
    ]

    for ds, part in valid.groupby("dataset"):
        summary.append(
            f"- {ds.upper()} has {len(part.groupby(['width', 'height']))} native sizes. "
            f"Width {part.width.min()}–{part.width.max()} px, height "
            f"{part.height.min()}–{part.height.max()} px, width/height "
            f"{part.aspect.min():.3f}–{part.aspect.max():.3f}."
        )

    summary += [
        "",
        "ISM metadata supplies a path and anomaly class for each crop. No official "
        "partition or panel/site key is supplied. The release table overcounts Cracking "
        "by 1, Hot-Spot by 2, Hot-Spot-Multi by 1, Offline-Module by 1 and Soiling by 1. "
        "The archive totals 20,000. ISM uses an image-level split constrained by verified "
        "duplicates. Repeated physical panels across unlinked images remain possible.",
        "",
        "PVF original TIFFs supply rendered RGB values. Preserve color and replicate "
        "ISM grayscale into three channels. The data do not establish a conversion from "
        "pixel values to physical temperatures. Each resized version has the same 5,579 unique crop IDs. In the 112 x 112 version, 994 crop paths change folder relative to the originals. The two resized PVF versions are indexed "
        "separately and omitted from the model inputs. See pvf_variants.csv.",
        "",
        "## Official PVF partition and source-frame investigation",
        "",
    ]

    if not frames.empty:
        confirmed = frames[frames.confirmed]

        pv = data[data.dataset == "pvf"]

        official = pv.groupby("official").size()

        same = set(pv.loc[pv.split == "test", "path"]) == set(
            pv.loc[pv.official == "test", "path"]
        )

        summary += [
            f"The official folders contain {official.get('train', 0):,} training and "
            f"{official.get('test', 0):,} test originals. Parsing the full capture "
            f"timestamp, frame number and thermal suffix gives {pv.frame.nunique():,} "
            f"candidate frames. {len(frames)} identifiers occur in both folders, "
            f"covering {frames.train.sum():,} training and {frames.test.sum():,} test crops.",
            "",
            "For every candidate, compare the full native TIFF coordinate reference, "
            "pixel scales and fractional grid origin. Require both offsets to be integral "
            "within 0.0001 pixel. Compare the grid against other frame identifiers on the "
            "same acquisition date. Where rectangles intersect, compare textured RGB "
            "regions of at least 64 shared pixels exactly, after removing border-connected pure-black exterior fill from each crop. No overlap of valid content gives no pixel evidence. A matching capture ID plus a distinctive "
            "grid or exact textured overlap corroborates the relationship. Conflicting "
            "textured pixels leave a group unresolved. Adjacent crops from one exposure "
            "can depict different modules.",
            "",
            frames.groupby(["basis", "confirmed"])[["train", "test"]]
            .agg("sum")
            .to_markdown(),
            "",
            f"Corroborated {len(confirmed)} of {len(frames)} candidate frames. "
            f"Number of cross-folder pairs with identical textured overlap: {int(frames.identical_pairs.sum())}. "
            f"Number with conflicting textured overlap: {int(frames.differing_pairs.sum())}. "
            "The evidence CSV records paths, control counts, pixel comparisons and decisions.",
            "",
            f"Each candidate had {int(frames.controls.min())} to {int(frames.controls.max())} "
            f"other same-day frame IDs for comparison. The number sharing the candidate grid "
            f"was {int(frames.matching_controls.sum())} across comparisons. "
            f"{int(frames.masked_or_uninformative_pairs.sum())} intersecting crop pairs had "
            "insufficient shared foreground texture. Full parent exposures are unavailable, "
            "so the remaining attribution relies on the capture ID and independent grid evidence.",
            "",
            frame_example(data, frames),
            "",
            (
                "The corrected split retains the official test cohort and removes "
                "corroborated related training crops before group-stratified validation."
                if same
                else "Unresolved identity links prevented verification of the "
                "official holdout. The primary corrected partition retains eligible crops "
                "and assigns entire candidate frames to new seed-42 folds. This avoids "
                "discarding training crops on filename evidence alone. The original "
                "folder for every image is retained in the manifest."
            ),
            "",
            f"{pv.epsg.notna().sum()} originals carry a parsed projected CRS. "
            "The authors report eight plants. Frame grouping establishes no plant-level "
            "or panel-level independence. Dates or coordinates alone do not identify a plant.",
        ]

    summary += [
        "",
        "## Persistent splits and duplicate checks",
        "",
        splits.to_markdown(),
        "",
        f"The evidence table contains {sum(pairs.method.str.startswith('pHash')):,} "
        "perceptual candidates screened at 64-bit pHash distance 0 or 1. Only equal-size "
        "textured images (RGB standard deviation ≥12) with maximum native channel "
        "difference ≤2 and mean difference ≤0.25 are joined as near-duplicates. "
        "Matching decoded RGB hashes are grouped separately. This conservative screen "
        "can miss transformed relatives. Cross-collection copies and binary conflicts "
        "are excluded. See duplicate_evidence.csv and exclusions.csv.",
        "",
        f"{int((pairs.method.str.startswith('pHash') & pairs.confirmed).sum())} perceptual "
        "candidate passed native-pixel confirmation. In ISM a near-identical crop appeared "
        "as Diode (1448.jpg) and No-Anomaly (16999.jpg). Their maximum grayscale difference "
        "was 2/255, with a mean of 0.205/255. Both were excluded. The release-layout CSV "
        "compares original archive entries with extracted files and ISM metadata paths.",
        "",
        "## Provenance and reproduction",
        "",
    ]

    for ds in data.dataset.unique():
        info = read_json(RAW / ds / "provenance.json")

        summary.append(
            f"- {ds.upper()} revision `{info['revision']}`, SHA-256 "
            f"`{info['sha256']}`, {info['bytes']:,} bytes. [Archive]({info['url']})"
        )

    summary += [
        "",
        "ISM comes from Raptor Maps aerial thermal inspections, with an MIT "
        "notice in the release. PVF-10 permits noncommercial PV fault research and "
        "requires citation. Commercial use needs a written license. "
        "[ISM release](https://github.com/RaptorMaps/InfraredSolarModules) · "
        "[PVF-10 license](https://github.com/wangbobby1026/PVF-Dataset/blob/master/LICENSE.md) · "
        "[Wang et al., Applied Energy, 2024](https://doi.org/10.1016/j.apenergy.2024.124187)",
    ]

    (STATS / "DATASET_AUDIT.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
