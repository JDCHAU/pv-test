"""Label harmonization for ISM and PVF-10.

Three label levels are available for every crop of the frozen splits:

* ``native``: the dataset's own class name (column ``cls`` of the manifests). PVF
  folder prefixes are stripped, because the official train and test folders number
  the classes differently. Classes are always matched by name.
* ``binary``: 0 = healthy, 1 = anomaly, taken from ``configs/labels.json``.
* ``coarse``: a shared five-group taxonomy (healthy, cell, electrical, external,
  damage) for analyses that need a common anomaly vocabulary across both datasets.
  ``-1`` marks a crop that has no reliable coarse class and should be ignored by a
  coarse-label task while it remains valid for the binary task:

  - PVF ``junction box heat`` has no counterpart in ISM and no unambiguous group.
  - Six ISM pairs are pixel-identical but carry different native anomaly classes.
    Both members share a binary label and a split, so they are kept for the binary
    task and masked for the coarse task. ``check_ism_conflicts`` verifies the pairs
    against the manifest; ``check_ism_conflict_rows`` verifies the pairs inside one
    split file without opening any other file.

``binary`` and ``coarse`` indices name the same class in both datasets, so they can be
pooled in the ``combined`` training source. ``native_idx`` is dataset-specific (ISM has
12 classes, PVF-10 has 10, and the same index names different classes), so it is only
valid for one dataset at a time (``class_names``).
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.common import PROCESSED, ROOT, read_json

DATASETS = ("ism", "pvf")
SOURCES = ("ism", "pvf", "combined")
SPLITS = ("train", "val", "test")
BINARY_NAMES = ("healthy", "anomaly")
COARSE_NAMES = ("healthy", "cell", "electrical", "external", "damage")
MASKED = -1

COARSE_MAP: dict[str, dict[str, str | None]] = {
    "ism": {
        "No-Anomaly": "healthy",
        "Cell": "cell",
        "Cell-Multi": "cell",
        "Hot-Spot": "cell",
        "Hot-Spot-Multi": "cell",
        "Diode": "electrical",
        "Diode-Multi": "electrical",
        "Offline-Module": "electrical",
        "Shadowing": "external",
        "Vegetation": "external",
        "Soiling": "external",
        "Cracking": "damage",
    },
    "pvf": {
        "healthy panel": "healthy",
        "hot cell": "cell",
        "substring open circuit": "electrical",
        "short circuit panel": "electrical",
        "string short circuit": "electrical",
        "shadow": "external",
        "Debris cover": "external",
        "bottom dirt": "external",
        "break": "damage",
        "junction box heat": None,
    },
}

ISM_CONFLICT_PAIRS = (
    (3915, 7027),
    (4518, 161),
    (7387, 1124),
    (543, 5171),
    (450, 7484),
    (6888, 483),
)
ISM_CONFLICT_IDS = frozenset(i for pair in ISM_CONFLICT_PAIRS for i in pair)


@lru_cache(maxsize=1)
def binary_map() -> dict[str, dict[str, list]]:
    """``dataset -> native class -> [binary label, category]`` from configs/labels.json."""
    return read_json(ROOT / "configs/labels.json")


def native_classes(dataset: str) -> list[str]:
    """Sorted native class names. The list position is the ``native_idx`` column."""
    return sorted(binary_map()[dataset])


def source_datasets(source: str) -> tuple[str, ...]:
    """Datasets of a training source: ``"ism"``, ``"pvf"`` or ``"combined"`` (both)."""
    if source == "combined":
        return DATASETS
    if source in DATASETS:
        return (source,)
    raise ValueError(f"source must be one of {SOURCES}, got {source!r}")


def class_names(label: str, dataset: str | None = None) -> tuple[str, ...]:
    """Class names in index order for the label column ``label``.

    ``dataset`` is only needed for ``native_idx``, which cannot be pooled.
    """
    if label == "binary":
        return BINARY_NAMES
    if label == "coarse":
        return COARSE_NAMES
    if label == "native_idx":
        if dataset not in DATASETS:
            raise ValueError(
                "native_idx is dataset-specific and needs one dataset; "
                "use label='binary' or 'coarse' for combined data"
            )
        return tuple(native_classes(dataset))
    raise ValueError(f"unknown label {label!r}")


def strip_prefix(name: str) -> str:
    """Remove the two-digit PVF folder prefix, e.g. ``03Debris cover``."""
    return re.sub(r"^\d{2}", "", name)


def ism_file_id(path: str) -> int:
    """Numeric ISM image ID, e.g. ``.../images/3915.jpg`` -> 3915."""
    return int(Path(path).stem)


def coarse_label(dataset: str, native: str, path: str = "") -> int:
    """Index into ``COARSE_NAMES`` or ``MASKED``."""
    if dataset == "ism" and path and ism_file_id(path) in ISM_CONFLICT_IDS:
        return MASKED
    group = COARSE_MAP[dataset][native]
    return MASKED if group is None else COARSE_NAMES.index(group)


@lru_cache(maxsize=1)
def check_ism_conflicts() -> bool:
    """Each masked ISM pair must share decoded pixels and differ in native class."""
    m = pd.read_csv(
        PROCESSED / "manifest.csv", usecols=["dataset", "path", "cls", "pixel_sha"]
    )
    m = m[m.dataset == "ism"].assign(fid=lambda d: d.path.map(ism_file_id))
    for pair in ISM_CONFLICT_PAIRS:
        rows = m[m.fid.isin(pair)]
        assert len(rows) == 2, f"ISM pair {pair} not in manifest"
        assert rows.pixel_sha.nunique() == 1, f"ISM pair {pair} differs in pixels"
        assert rows.cls.nunique() == 2, f"ISM pair {pair} has one native class"
    return True


def check_ism_conflict_rows(rows: pd.DataFrame) -> None:
    """Check the masked ISM pairs that occur in ``rows`` (the rows of one split file).

    A pair found here must be complete, pixel-identical and differ in native class.
    """
    ism = rows[rows.dataset == "ism"]
    fid = ism.path.map(ism_file_id)
    for pair in ISM_CONFLICT_PAIRS:
        members = ism[fid.isin(pair)]
        if members.empty:
            continue
        assert len(members) == 2, f"ISM pair {pair} is split across files"
        assert members.pixel_sha.nunique() == 1, f"ISM pair {pair} differs in pixels"
        assert members.cls.nunique() == 2, f"ISM pair {pair} has one native class"


def annotate(dataset: str, rows: pd.DataFrame) -> pd.DataFrame:
    """Add harmonized label columns to manifest rows of one dataset.

    Added columns: ``sample_id``, ``native``, ``native_idx``, ``binary``, ``category``
    and ``coarse``. The manifest's own ``native`` column (raw folder name) is
    replaced by the prefix-free class name. ``binary`` must equal the manifest label.
    """
    assert dataset in DATASETS, dataset
    mapping = binary_map()[dataset]
    native = rows["cls"].astype(str).map(strip_prefix)
    unknown = set(native) - set(mapping)
    assert not unknown, f"unmapped {dataset} classes: {sorted(unknown)}"
    index = {name: i for i, name in enumerate(native_classes(dataset))}
    out = rows.copy()
    out["sample_id"] = [f"{dataset}:{p}" for p in rows.path]
    out["native"] = native.values
    out["native_idx"] = native.map(index).astype(int).values
    out["binary"] = native.map(lambda n: mapping[n][0]).astype(int).values
    out["category"] = native.map(lambda n: mapping[n][1]).values
    out["coarse"] = [coarse_label(dataset, n, p) for n, p in zip(native, rows.path)]
    if "label" in rows:
        assert (out.binary.values == rows.label.values).all(), "binary != manifest"
    return out
