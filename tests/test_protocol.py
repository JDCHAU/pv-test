"""Regression tests for leakage controls, evaluation and model inputs."""

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.common import PROCESSED, ROOT, read_json
from src.datasets.loader import Crops
from src.evaluation.metrics import metrics


def test_metrics() -> None:
    target = np.array([0, 0, 1, 1])
    score = np.array([0.1, 0.7, 0.8, 0.9])
    m = metrics(target, score)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 0, 2)
    assert m["accuracy"] == m["balanced_accuracy"] == 0.75
    assert np.isclose(m["macro_f1"], (2 / 3 + 0.8) / 2)
    assert m["auroc"] == 1 and m["precision"] == 2 / 3 and m["recall"] == 1
    assert metrics(np.array([1, 1]), np.array([0.7, 0.8]))["auroc"] is None


def test_manifest_and_labels() -> None:
    data = pd.read_csv(PROCESSED / "manifest.csv")
    use = data[data.split != "excluded"]
    assert use.path.is_unique
    for col in ("group", "pixel_sha", "frame"):
        assert use.dropna(subset=[col]).groupby(col).split.nunique().max() == 1
    for _, rows in use.groupby(["dataset", "split"]):
        assert set(rows.label) == {0, 1}
    aliases = read_json(ROOT / "configs/pvf_aliases.json")
    for row in data[data.dataset == "pvf"].itertuples():
        assert aliases[row.official][row.native] == row.cls
    for row in use.itertuples():
        assert (row.label == 0) == (row.cls in {"healthy panel", "No-Anomaly"})


def test_transforms() -> None:
    cfg = read_json(ROOT / "configs/experiments.json")
    for ds in ("pvf", "ism"):
        rows = pd.read_csv(PROCESSED / f"{ds}_val.csv").head(1)
        crops = Crops(rows, cfg)
        x, y = crops[0]
        assert (
            tuple(x.shape) == (3, 128, 128) and x.dtype == torch.float32 and y in (0, 1)
        )
        assert torch.equal(x, crops[0][0])
        with Image.open(ROOT / rows.iloc[0].path) as im:
            if im.width / im.height < 0.95:
                assert torch.count_nonzero(x[:, :, 0]) == 0


def test_pvf_frame_evidence() -> None:
    """The corrected cohort excludes only corroborated frame matches."""
    from src.common import STATS
    from src.datasets.frames import overlap

    evidence = pd.read_csv(STATS / "pvf_frame_evidence.csv")
    data = pd.read_csv(STATS / "inventory.csv")
    manifest = pd.read_csv(PROCESSED / "manifest.csv")
    excluded = manifest[manifest.reason == "corroborated source frame in official test"]
    assert set(evidence.loc[evidence.confirmed, "frame"]) == set(excluded.frame)
    assert len(excluded) == evidence.loc[evidence.confirmed, "train"].sum()
    exact = evidence[evidence.identical_pairs > 0].iloc[0]
    crops = data[data.frame == exact.frame]
    matches = [
        overlap(a, b)
        for _, a in crops[crops.official == "train"].iterrows()
        for _, b in crops[crops.official == "test"].iterrows()
    ]
    assert sum(n for _, n, matched in matches if matched) == exact.overlap_pixels
    for frame in evidence[
        evidence.basis == "distinctive native grid and capture ID"
    ].itertuples():
        assert (
            frame.controls > 0
            and frame.matching_controls == 0
            and frame.differing_pairs == 0
        )


def test_conservative_near_duplicate_decisions() -> None:
    """Perceptual hash agreement alone cannot merge a pair."""
    from src.common import STATS

    pairs = pd.read_csv(STATS / "duplicate_evidence.csv")
    candidates = pairs[pairs.method.str.startswith("pHash")]
    data = pd.read_csv(PROCESSED / "manifest.csv").set_index("path")
    assert len(candidates) > candidates.confirmed.sum() > 0
    for row in candidates[candidates.confirmed].itertuples():
        with (
            Image.open(ROOT / row.first) as left,
            Image.open(ROOT / row.second) as right,
        ):
            diff = np.abs(
                np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
            )
        assert diff.max() <= 2 and diff.mean() <= 0.25
        assert data.loc[row.first, "group"] == data.loc[row.second, "group"]
