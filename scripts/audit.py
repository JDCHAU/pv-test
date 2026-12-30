"""Audit original images and write manifests and the standalone preliminary report."""

import pandas as pd

from src.common import PROCESSED, STATS
from src.datasets.frames import investigate
from src.datasets.inventory import inventory
from src.datasets.release import check_layout
from src.datasets.splits import assign, duplicate_groups


def main(reuse_inventory: bool = False) -> None:
    """Run complete verification before importing any model or training code."""
    STATS.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    check_layout()
    if reuse_inventory:
        data = pd.read_csv(STATS / "inventory.csv", dtype={"phash": str, "sample": str})
        for col in ("frame", "official", "reason", "native", "cls"):
            data[col] = data[col].fillna("")
    else:
        data = inventory()
        data.to_csv(STATS / "inventory.csv", index=False)
    print("Decoded", len(data), "inventory records", flush=True)
    frames = investigate(data)
    frames.to_csv(STATS / "pvf_frame_evidence.csv", index=False)
    print(
        "Frame evidence",
        frames.basis.value_counts().to_dict() if len(frames) else {},
        flush=True,
    )
    groups, pairs = duplicate_groups(data)
    pairs.to_csv(STATS / "duplicate_evidence.csv", index=False)
    data = assign(data, frames, groups)
    cols = [
        "dataset",
        "path",
        "native",
        "cls",
        "label",
        "category",
        "official",
        "frame",
        "duplicate_group",
        "group",
        "split",
        "reason",
        "pixel_sha",
    ]
    data[cols].to_csv(PROCESSED / "manifest.csv", index=False, lineterminator="\r\n")
    for (ds, split), part in data[data.split != "excluded"].groupby(
        ["dataset", "split"]
    ):
        part[cols].to_csv(
            PROCESSED / f"{ds}_{split}.csv", index=False, lineterminator="\r\n"
        )
    data.loc[data.reason != "", cols].to_csv(STATS / "exclusions.csv", index=False)
    from src.datasets.report import report

    report(data, frames, pairs)
    print("Standalone audit complete.", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-inventory", action="store_true")
    main(parser.parse_args().reuse_inventory)
