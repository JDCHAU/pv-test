"""Tests for combined-source loading, label pooling, training sampling and image paths.

Tests marked ``needs_raw`` decode original images and are skipped when they are not
available (``data/raw`` or ``PV_RAW_DIR``).
"""

import builtins
import io
import itertools
import os
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

from src.common import ROOT
from src.datasets import labels, paths, preprocess as pp, sampling, splits_lock
from src.datasets.pv_dataset import PVDataset, make_loader

HAS_RAW = (paths.raw_dir() / "ism/InfraredSolarModules").exists() and (
    paths.raw_dir() / "pvf/PVF-10/PVF_10_Ori"
).exists()
needs_raw = pytest.mark.skipif(not HAS_RAW, reason="original images not available")

# split: (ISM, PVF-10, combined)
EXPECTED = {"train": (15997, 2541, 18538), "val": (1999, 306, 2305), "test": (2002, 554, 2556)}


@pytest.fixture(scope="module")
def combined():
    return {sp: splits_lock.read_source("combined", sp) for sp in labels.SPLITS}


# Combined source -----------------------------------------------------------------------


@pytest.mark.parametrize("split", labels.SPLITS)
def test_combined_counts(split, combined):
    ism, pvf, total = EXPECTED[split]
    rows = combined[split]
    assert len(rows) == total == ism + pvf
    assert rows.dataset.value_counts().to_dict() == {"ism": ism, "pvf": pvf}
    files = splits_lock.lock()["files"]
    assert total == files[f"ism_{split}.csv"]["rows"] + files[f"pvf_{split}.csv"]["rows"]
    assert rows.sample_id.is_unique and rows.path.is_unique
    assert (rows.split == split).all()


@pytest.mark.parametrize("split", labels.SPLITS)
def test_combined_is_the_unchanged_frozen_splits(split, combined):
    parts = [splits_lock.read_split(ds, split) for ds in labels.DATASETS]
    pd.testing.assert_frame_equal(combined[split], pd.concat(parts, ignore_index=True))
    for ds, part in zip(labels.DATASETS, parts):  # each dataset is recoverable as is
        own = combined[split][combined[split].dataset == ds].reset_index(drop=True)
        pd.testing.assert_frame_equal(own, part)


def test_single_sources_equal_read_split():
    for ds in labels.DATASETS:
        pd.testing.assert_frame_equal(
            splits_lock.read_source(ds, "val"), splits_lock.read_split(ds, "val")
        )
    assert labels.source_datasets("combined") == labels.DATASETS
    with pytest.raises(ValueError, match="source"):
        labels.source_datasets("both")


def test_combined_splits_do_not_share_crops(combined):
    for a, b in itertools.combinations(labels.SPLITS, 2):
        for key in ("sample_id", "path", "pixel_sha", "group"):
            assert not set(combined[a][key]) & set(combined[b][key]), (a, b, key)


@pytest.mark.parametrize("source", labels.SOURCES)
def test_training_data_never_opens_test_records(source, monkeypatch):
    opened = []

    def spy(original):
        def checked(path, *args, **kwargs):
            if isinstance(path, (str, os.PathLike)):
                opened.append(Path(path).name)
            return original(path, *args, **kwargs)

        return checked

    monkeypatch.setattr(builtins, "open", spy(builtins.open))
    monkeypatch.setattr(io, "open", spy(io.open))
    for split in ("train", "val"):
        PVDataset(source, split, label="coarse", cache=False)
    assert any(name.endswith("_train.csv") for name in opened)
    assert not [n for n in opened if n == "manifest.csv" or n.endswith("_test.csv")]


def test_split_reader_checks_masked_pairs():
    rows = pd.read_csv(splits_lock.split_path("ism", "train"), keep_default_na=False)
    labels.check_ism_conflict_rows(rows)
    member = rows.path.map(labels.ism_file_id).isin(labels.ISM_CONFLICT_IDS)
    first = rows.index[member][0]
    with pytest.raises(AssertionError, match="split across files"):
        labels.check_ism_conflict_rows(rows.drop(index=first))
    changed = rows.assign(pixel_sha=rows.pixel_sha.mask(rows.index == first, "x"))
    with pytest.raises(AssertionError, match="differs in pixels"):
        labels.check_ism_conflict_rows(changed)


def test_combined_rejects_a_modified_split(monkeypatch):
    files = dict(splits_lock.lock()["files"])
    files["pvf_train.csv"] = dict(files["pvf_train.csv"], sha256="0" * 64)
    monkeypatch.setattr(splits_lock, "lock", lambda: {"files": files})
    with pytest.raises(ValueError, match="frozen splits were modified"):
        splits_lock.read_source("combined", "train")
    assert len(splits_lock.read_source("ism", "train")) == 15997


# Labels in combined data ----------------------------------------------------------------


def test_combined_binary_labels(combined):
    mapping = labels.binary_map()
    for rows in combined.values():
        expected = [mapping[d][n][0] for d, n in zip(rows.dataset, rows.native)]
        assert rows.binary.tolist() == expected
        assert (rows.binary == rows.label).all()
        assert set(rows.binary) == {0, 1}


def test_combined_coarse_indices_are_shared(combined):
    for rows in combined.values():
        kept = rows[rows.coarse != labels.MASKED]
        groups = [labels.COARSE_MAP[d][n] for d, n in zip(kept.dataset, kept.native)]
        assert [labels.COARSE_NAMES[i] for i in kept.coarse] == groups
        for ds in labels.DATASETS:
            assert set(kept[kept.dataset == ds].coarse) == set(range(5))


def test_native_indices_are_not_pooled(combined):
    assert len(labels.native_classes("ism")) == 12
    assert len(labels.native_classes("pvf")) == 10
    with pytest.raises(ValueError, match="dataset-specific"):
        PVDataset("combined", "val", label="native_idx", cache=False)
    mixed = combined["val"].groupby("dataset").head(3)
    with pytest.raises(ValueError, match="dataset-specific"):
        PVDataset("ism", "val", label="native_idx", rows=mixed, cache=False)
    with pytest.raises(ValueError, match="dataset-specific"):
        labels.class_names("native_idx")
    single = PVDataset("pvf", "val", label="native_idx", cache=False)
    assert single.classes == tuple(labels.native_classes("pvf"))


def test_combined_dataset_rows_targets_and_classes(combined):
    data = PVDataset("combined", "val", cache=False)
    pd.testing.assert_frame_equal(data.rows, combined["val"])
    assert len(data) == 2305 and data.datasets == labels.DATASETS
    assert data.classes == labels.BINARY_NAMES
    assert data.targets.tolist() == combined["val"].binary.tolist()
    coarse = PVDataset("combined", "val", label="coarse", cache=False)
    assert len(coarse) == int((combined["val"].coarse != labels.MASKED).sum())
    assert coarse.classes == labels.COARSE_NAMES and coarse.datasets == labels.DATASETS
    assert labels.MASKED not in coarse.class_counts()
    assert PVDataset("ism", "val", cache=False).datasets == ("ism",)


# Training sampling -----------------------------------------------------------------------


class Indexed(Dataset):
    """Each item is its own position; ``rows`` carries the dataset column."""

    def __init__(self, n_ism: int, n_pvf: int):
        self.rows = pd.DataFrame({"dataset": ["ism"] * n_ism + ["pvf"] * n_pvf})

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return index


def epoch(loader) -> list[int]:
    return torch.cat(list(loader)).tolist()


def test_dataset_shares():
    ids = ["ism"] * 90 + ["pvf"] * 10
    assert sampling.dataset_shares(ids) == {"ism": 0.9, "pvf": 0.1}
    assert sampling.dataset_shares(ids, "balanced") == {"ism": 0.5, "pvf": 0.5}
    assert sampling.dataset_shares(ids, {"ism": 3, "pvf": 1}) == {"ism": 0.75, "pvf": 0.25}
    for bad in ({"ism": 1}, {"ism": 1, "pvf": 0}, {"ism": 1, "pvf": 1, "x": 1}, "uniform"):
        with pytest.raises(ValueError):
            sampling.dataset_shares(ids, bad)


def test_default_training_loader_is_unchanged():
    data = Indexed(90, 10)
    reference = DataLoader(
        data, batch_size=7, shuffle=True, generator=torch.Generator().manual_seed(3)
    )
    assert epoch(make_loader(data, batch_size=7, train=True, seed=3)) == epoch(reference)
    assert epoch(make_loader(data, batch_size=7)) == list(range(100))


def test_balanced_sampling_counts_and_repeats():
    data = Indexed(90, 10)
    drawn = Counter(epoch(make_loader(data, 8, train=True, sampling="balanced")))
    assert drawn.total() == 100
    ism = {i: c for i, c in drawn.items() if i < 90}
    assert len(ism) == 50 and set(ism.values()) == {1}  # half the epoch, no repeats
    assert all(drawn[i] == 5 for i in range(90, 100))  # PVF-10 crops 5 times each
    weighted = epoch(
        make_loader(data, 8, train=True, sampling={"ism": 0.7, "pvf": 0.3}, num_samples=40)
    )
    assert len(weighted) == 40 and sum(i >= 90 for i in weighted) == 12


def test_balanced_sampling_is_reproducible_and_varies_by_epoch():
    data = Indexed(90, 10)
    loader = make_loader(data, 8, train=True, seed=5, sampling="balanced")
    first, second = epoch(loader), epoch(loader)
    assert first != second
    again = make_loader(data, 8, train=True, seed=5, sampling="balanced")
    assert epoch(again) == first and epoch(again) == second
    other = make_loader(data, 8, train=True, seed=6, sampling="balanced")
    assert epoch(other) != first


def test_evaluation_loaders_are_never_resampled():
    data = Indexed(90, 10)
    with pytest.raises(ValueError, match="training"):
        make_loader(data, 8, train=False, sampling="balanced")
    with pytest.raises(ValueError, match="num_samples"):
        make_loader(data, 8, train=True, num_samples=50)
    with pytest.raises(TypeError, match="rows"):
        make_loader(TensorDataset(torch.arange(4)), 2, train=True, sampling="balanced")


def test_balanced_sampling_on_the_combined_training_split():
    train = PVDataset("combined", "train", cache=False)
    order = list(sampling.DatasetBalancedSampler(train.rows.dataset, "balanced", seed=0))
    assert len(order) == len(train) == 18538
    drawn = train.rows.iloc[order]
    assert drawn.dataset.value_counts().to_dict() == {"ism": 9269, "pvf": 9269}
    assert drawn[drawn.dataset == "ism"].sample_id.is_unique
    assert set(drawn[drawn.dataset == "pvf"].sample_id) == set(
        train.rows[train.rows.dataset == "pvf"].sample_id
    )


# Image location --------------------------------------------------------------------------


def test_image_directory_is_configurable(monkeypatch, tmp_path):
    rel = "data/raw/ism/InfraredSolarModules/images/3915.jpg"
    monkeypatch.delenv(paths.RAW_ENV, raising=False)
    assert paths.image_path(rel) == ROOT / rel
    monkeypatch.setenv(paths.RAW_ENV, str(tmp_path))
    assert paths.raw_dir() == tmp_path
    assert paths.image_path(rel) == tmp_path / "ism/InfraredSolarModules/images/3915.jpg"
    assert paths.image_path("configs/labels.json") == ROOT / "configs/labels.json"


@needs_raw
def test_combined_items_from_both_datasets(combined, monkeypatch, tmp_path):
    rows = combined["val"].groupby("dataset").head(4).reset_index(drop=True)
    cfg = pp.preset("gray3", size=32)
    data = PVDataset("combined", "val", cfg, rows=rows, return_index=True)
    assert data.images.shape == (8, 3, 32, 32)
    x, y, i = data[5]
    assert x.shape == (3, 32, 32) and int(y) == rows.binary[5] and rows.dataset[i] == "pvf"
    monkeypatch.setenv(paths.RAW_ENV, str(paths.raw_dir().resolve()))
    assert torch.equal(PVDataset("combined", "val", cfg, rows=rows).images, data.images)
    monkeypatch.setenv(paths.RAW_ENV, str(tmp_path))
    with pytest.raises(FileNotFoundError):
        PVDataset("combined", "val", cfg, rows=rows)
