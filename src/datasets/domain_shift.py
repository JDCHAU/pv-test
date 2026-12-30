"""Measure the domain shift between ISM and PVF-10 on the frozen splits.

All statistics are computed from the frozen split rows (``read_split``) and the
original images (``data/raw`` or ``PV_RAW_DIR``). Nothing here depends on a model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image

from src.datasets.labels import COARSE_MAP, COARSE_NAMES, DATASETS, MASKED, SPLITS
from src.datasets.paths import image_path
from src.datasets.splits_lock import read_split


def frozen_rows() -> pd.DataFrame:
    """All rows of the six frozen split files with harmonized labels."""
    parts = [read_split(ds, sp) for ds in DATASETS for sp in SPLITS]
    return pd.concat(parts, ignore_index=True)


def image_stats(path: str) -> dict:
    """Native size, colour encoding and intensity statistics of one original crop."""
    with Image.open(image_path(path)) as im:
        im.load()
        mode = im.mode
        rgb = np.asarray(im.convert("RGB"), dtype=np.int16)
        gray = np.asarray(im.convert("L"), dtype=np.float64)
        hsv = np.asarray(im.convert("RGB").convert("HSV"), dtype=np.float64)
    black = (rgb == 0).all(axis=2)
    colours = np.unique(rgb.reshape(-1, 3), axis=0).shape[0]
    chroma = (rgb.max(axis=2) - rgb.min(axis=2)).astype(np.float64)
    return dict(
        width=rgb.shape[1],
        height=rgb.shape[0],
        mode=mode,
        colored=bool(chroma.max() > 0),
        unique_colours=int(colours),
        saturation=float(hsv[..., 1].mean() / 255),
        chroma=float(chroma.mean() / 255),
        black_fraction=float(black.mean()),
        gray_mean=float(gray.mean() / 255),
        gray_std=float(gray.std() / 255),
        gray_mean_fg=float(gray[~black].mean() / 255) if (~black).any() else 0.0,
        gray_std_fg=float(gray[~black].std() / 255) if (~black).any() else 0.0,
    )


def measure(rows: pd.DataFrame) -> pd.DataFrame:
    """One row of ``image_stats`` per crop, joined with its labels."""
    stats = pd.DataFrame([image_stats(p) for p in rows.path])
    keep = ["dataset", "split", "path", "native", "category", "binary", "coarse"]
    out = pd.concat([rows[keep].reset_index(drop=True), stats], axis=1)
    out["aspect"] = out.width / out.height
    out["landscape"] = out.width > out.height
    out["upscale_224"] = 224 / out[["width", "height"]].max(axis=1)
    return out


def resolution_table(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ds, g in m.groupby("dataset"):
        sizes = len(g[["width", "height"]].drop_duplicates())
        row: dict = dict(dataset=ds, crops=len(g), distinct_sizes=sizes)
        for col in ("width", "height", "aspect", "upscale_224"):
            q = g[col].quantile([0, 0.05, 0.5, 0.95, 1]).round(2).tolist()
            row[col] = "{} / {} / {} / {} / {}".format(*[f"{v:g}" for v in q])
        row["landscape_share"] = round(g.landscape.mean(), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def encoding_table(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ds, g in m.groupby("dataset"):
        rows.append(
            dict(
                dataset=ds,
                file_mode=", ".join(sorted(g["mode"].unique())),
                colored_share=round(g.colored.mean(), 3),
                unique_colours_median=int(g.unique_colours.median()),
                saturation_mean=round(g.saturation.mean(), 3),
                black_fill_mean=round(g.black_fraction.mean(), 3),
                gray_mean_fg=round(g.gray_mean_fg.mean(), 3),
                gray_std_fg_within_crop=round(g.gray_std_fg.mean(), 3),
                gray_mean_fg_sd_across_crops=round(g.gray_mean_fg.std(), 3),
            )
        )
    return pd.DataFrame(rows)


def intensity_by_class(m: pd.DataFrame) -> pd.DataFrame:
    """Mean foreground gray level and contrast per dataset and binary class."""
    g = m.groupby(["dataset", "binary"]).agg(
        crops=("path", "size"),
        gray_mean_fg=("gray_mean_fg", "mean"),
        gray_std_fg=("gray_std_fg", "mean"),
        black_fill=("black_fraction", "mean"),
    )
    return g.round(3).reset_index()


def class_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Native class counts per split, with binary label and coarse group."""
    t = pd.crosstab([rows.dataset, rows.native], rows.split)
    t = t.reindex(columns=list(SPLITS), fill_value=0)
    t["total"] = t.sum(axis=1)
    t = t.reset_index()
    first = rows.drop_duplicates(["dataset", "native"]).set_index(["dataset", "native"])
    t["binary"] = [int(first.binary[d, n]) for d, n in zip(t.dataset, t.native)]
    t["coarse"] = [COARSE_MAP[d][n] or "masked" for d, n in zip(t.dataset, t.native)]
    return t.sort_values(["dataset", "binary", "coarse", "native"]).reset_index(drop=True)


def binary_table(rows: pd.DataFrame) -> pd.DataFrame:
    t = pd.crosstab([rows.dataset, rows.split], rows.binary)
    t = t.rename(columns={0: "healthy", 1: "anomaly"})
    t["anomaly_share"] = (t.anomaly / t.sum(axis=1)).round(3)
    order = pd.MultiIndex.from_product([DATASETS, SPLITS])
    return t.reindex(order).reset_index(names=["dataset", "split"])


def coarse_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Shared anomaly groups: native classes, counts and shares in each dataset."""
    out = []
    for i, name in enumerate([*COARSE_NAMES, "masked"]):
        code = MASKED if name == "masked" else i
        row = {"coarse": name}
        for ds in DATASETS:
            r = rows[(rows.dataset == ds) & (rows.coarse == code)]
            row[f"{ds}_classes"] = ", ".join(sorted(r.native.unique())) or "-"
            row[f"{ds}_crops"] = len(r)
            row[f"{ds}_share"] = round(len(r) / (rows.dataset == ds).sum(), 3)
        out.append(row)
    return pd.DataFrame(out)
