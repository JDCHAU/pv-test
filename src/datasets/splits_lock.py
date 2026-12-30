"""Frozen ISM and PVF-10 splits: access, fingerprints and leakage checks.

The split CSV files in ``data/processed`` are produced by ``scripts/audit.py`` and are
treated as read-only. ``configs/splits.lock.json`` pins their SHA-256 digests and class
counts. ``read_split`` refuses a file whose digest differs from the lock, so every
consumer trains, selects and evaluates on the same rows. ``read_source`` combines the
ISM and PVF-10 files of one split without changing any row.
"""

from __future__ import annotations

import itertools

import pandas as pd

from src.common import PROCESSED, ROOT, read_json, save_json, sha
from src.datasets.labels import (
    DATASETS,
    ISM_CONFLICT_PAIRS,
    SPLITS,
    annotate,
    binary_map,
    check_ism_conflict_rows,
    check_ism_conflicts,
    ism_file_id,
    source_datasets,
)
from src.datasets.paths import image_path

LOCK_PATH = ROOT / "configs/splits.lock.json"
FROM_OFFICIAL_TEST = "corroborated source frame in official test"


def split_path(dataset: str, split: str):
    assert dataset in DATASETS and split in SPLITS, (dataset, split)
    return PROCESSED / f"{dataset}_{split}.csv"


def lock() -> dict:
    return read_json(LOCK_PATH)


def read_split(dataset: str, split: str, verify: bool = True) -> pd.DataFrame:
    """Rows of one frozen split with harmonized labels (see ``labels.annotate``).

    Only this split file, the lock and the label configuration are opened, so reading
    a training or validation split never opens test records.
    """
    path = split_path(dataset, split)
    if verify:
        expected = lock()["files"][path.name]["sha256"]
        actual = sha(path)
        if actual != expected:
            raise ValueError(
                f"{path.name} differs from configs/splits.lock.json "
                f"({actual[:12]} != {expected[:12]}). The frozen splits were modified."
            )
    rows = pd.read_csv(path, keep_default_na=False, dtype={"frame": str})
    check_ism_conflict_rows(rows)
    return annotate(dataset, rows).reset_index(drop=True)


def read_source(source: str, split: str, verify: bool = True) -> pd.DataFrame:
    """Rows of one split of a training source: ``"ism"``, ``"pvf"`` or ``"combined"``.

    A single dataset returns ``read_split``. ``"combined"`` concatenates the verified
    ISM rows and then the PVF-10 rows of the same split. No row or column is changed:
    ``dataset`` and ``sample_id`` identify every crop, so predictions can be scored per
    dataset or pooled.
    """
    parts = [read_split(ds, split, verify) for ds in source_datasets(source)]
    rows = pd.concat(parts, ignore_index=True)
    if not rows.sample_id.is_unique:
        raise ValueError(f"duplicate sample IDs in {source}/{split}")
    return rows


def read_manifest() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "manifest.csv", keep_default_na=False)


def _summary(path) -> dict:
    rows = pd.read_csv(path, keep_default_na=False)
    counts = rows.label.value_counts()
    return dict(
        sha256=sha(path),
        rows=len(rows),
        healthy=int(counts.get(0, 0)),
        anomaly=int(counts.get(1, 0)),
    )


def write_lock() -> dict:
    """Pin the current split files. Only needed after an intentional re-split."""
    files = {"manifest.csv": _summary(PROCESSED / "manifest.csv")}
    for ds, sp in itertools.product(DATASETS, SPLITS):
        files[split_path(ds, sp).name] = _summary(split_path(ds, sp))
    obj = {
        "description": "SHA-256 and binary class counts of the frozen split files.",
        "line_endings": "CRLF (enforced by .gitattributes)",
        "files": files,
    }
    save_json(LOCK_PATH, obj)
    return obj


def verify() -> list[tuple[str, bool, str]]:
    """Run every split and leakage check. Returns ``(name, passed, detail)`` rows."""
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, bool(ok), detail))

    pinned = lock()["files"]
    for name, entry in pinned.items():
        actual = _summary(PROCESSED / name)
        check(f"fingerprint {name}", actual == entry, f"{actual['rows']} rows")

    manifest = read_manifest()
    parts = {
        (ds, sp): read_split(ds, sp, verify=False)
        for ds, sp in itertools.product(DATASETS, SPLITS)
    }
    used = pd.concat(parts.values(), ignore_index=True)

    for ds in DATASETS:
        expect = manifest[(manifest.dataset == ds) & (manifest.split != "excluded")]
        got = pd.concat([parts[ds, sp] for sp in SPLITS])
        same = set(expect.path) == set(got.path) and len(expect) == len(got)
        check(f"{ds}: split files equal manifest assignment", same, f"{len(got)} rows")
        same_split = all(
            (parts[ds, sp].split == sp).all() for sp in SPLITS
        )
        check(f"{ds}: split column matches file", same_split)

    for sp in SPLITS:
        combined = pd.concat([parts[ds, sp] for ds in DATASETS], ignore_index=True)
        pinned_rows = sum(pinned[split_path(ds, sp).name]["rows"] for ds in DATASETS)
        check(
            f"combined/{sp}: ISM + PVF-10 rows, unique sample IDs",
            len(combined) == pinned_rows and combined.sample_id.is_unique,
            f"{len(combined)} rows",
        )

    check("paths unique across all splits", used.path.is_unique, f"{len(used)} rows")
    for key in ("group", "duplicate_group", "pixel_sha"):
        spans = used.groupby(key).apply(
            lambda g: g[["dataset", "split"]].drop_duplicates().shape[0],
            include_groups=False,
        )
        check(f"no {key} spans two splits or datasets", spans.max() == 1)

    pvf = used[used.dataset == "pvf"]
    framed = pvf[pvf.frame != ""]
    check(
        "pvf: no source frame spans two splits",
        framed.groupby("frame").split.nunique().max() == 1,
        f"{framed.frame.nunique()} frames",
    )
    check(
        "pvf: test equals the official test folder",
        set(pvf[pvf.split == "test"].path)
        == set(manifest[(manifest.dataset == "pvf") & (manifest.official == "test")].path),
    )
    check(
        "pvf: train/val come from the official train folder only",
        (pvf[pvf.split != "test"].official == "train").all(),
    )
    removed = manifest[manifest.reason == FROM_OFFICIAL_TEST]
    test_frames = set(pvf[pvf.split == "test"].frame)
    check(
        "pvf: train crops of test frames are excluded",
        set(removed.frame) <= test_frames and not (set(removed.path) & set(used.path)),
        f"{len(removed)} crops removed",
    )

    excluded = manifest[(manifest.split == "excluded") & (manifest.dataset == "ism")]
    check(
        "ism: class-conflicting near-duplicate excluded",
        {ism_file_id(p) for p in excluded.path} == {1448, 16999}
        and not (set(excluded.path) & set(used.path)),
    )
    ism = used[used.dataset == "ism"].assign(fid=lambda d: d.path.map(ism_file_id))
    paired = all(
        ism[ism.fid.isin(pair)].split.nunique() == 1 for pair in ISM_CONFLICT_PAIRS
    )
    check("ism: identical-pixel class-conflict pairs share a split", paired)
    try:
        conflicts = check_ism_conflicts()
    except AssertionError:
        conflicts = False
    check("ism: masked pairs are pixel-identical with two native classes", conflicts)

    for (ds, sp), rows in parts.items():
        check(f"{ds}/{sp}: both binary classes present", set(rows.binary) == {0, 1})
    mapping = binary_map()
    consistent = all(
        mapping[r.dataset][r.native][0] == r.label for r in used.itertuples()
    )
    check("binary labels follow configs/labels.json", consistent)
    return results


def check_images(dataset: str | None = None) -> list[str]:
    """Decode every split image and compare it with the manifest pixel hash.

    Requires the original images (``data/raw`` or ``PV_RAW_DIR``). Returns the paths
    that are missing or differ.
    """
    import hashlib

    import numpy as np
    from PIL import Image

    bad = []
    for ds, sp in itertools.product(DATASETS, SPLITS):
        if dataset and ds != dataset:
            continue
        for row in read_split(ds, sp, verify=False).itertuples():
            try:
                with Image.open(image_path(row.path)) as im:
                    rgb = np.asarray(im.convert("RGB"))
            except OSError:
                bad.append(row.path)
                continue
            digest = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes())
            if digest.hexdigest() != row.pixel_sha:
                bad.append(row.path)
    return bad
