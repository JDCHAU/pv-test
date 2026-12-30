"""Conservative duplicate screening and deterministic group-stratified partitions."""

from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from src.common import ROOT


class Groups:
    """Disjoint sets for joining verified related observations."""

    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, index: int) -> int:
        while index != self.parent[index]:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def join(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        self.parent[max(a, b)] = min(a, b)


def duplicate_groups(data: pd.DataFrame) -> tuple[Groups, pd.DataFrame]:
    """Confirm pHash candidates only with nearly identical native pixels and texture."""
    groups = Groups(len(data))
    rows = []
    valid = data[data.reason == ""]
    for _, members in valid.groupby("pixel_sha"):
        for i in members.index[1:]:
            groups.join(members.index[0], i)
            rows.append((members.index[0], i, "identical decoded RGB", True))
    # Scan one representative per exact-pixel group. Adjacent hash lookup avoids
    # a quadratic all-pairs matrix; pHash distances 0 and 1 only generate candidates.
    lookup = defaultdict(list)
    for i, row in valid.drop_duplicates("pixel_sha").iterrows():
        key = int(row.phash, 16)
        for k in [key] + [key ^ (1 << n) for n in range(64)]:
            for j in lookup.get(k, ()):
                ref = data.loc[j]
                same_shape = (row.width, row.height) == (ref.width, ref.height)
                confirmed = False
                if same_shape and min(row.contrast, ref.contrast) >= 12:
                    with (
                        Image.open(ROOT / row.path) as im,
                        Image.open(ROOT / ref.path) as other,
                    ):
                        delta = np.abs(
                            np.asarray(im.convert("RGB"), dtype=np.int16)
                            - np.asarray(other.convert("RGB"), dtype=np.int16)
                        )
                        confirmed = delta.max() <= 2 and delta.mean() <= 0.25
                rows.append(
                    (j, i, "pHash <= 1; native pixel validation", bool(confirmed))
                )
                if confirmed:
                    groups.join(j, i)
        lookup[key].append(i)
    pairs = pd.DataFrame(rows, columns=["first", "second", "method", "confirmed"])
    for col in ("first", "second"):
        pairs[col] = pairs[col].map(data.path)
    return groups, pairs


def fold(data: pd.DataFrame, n: int) -> pd.Index:
    """Select one seeded fold with class counts closest to the requested fraction."""
    splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=42)
    target = data.label.value_counts().sort_index() / n
    candidates = []
    for _, positions in splitter.split(data, data.label, data.group):
        subset = data.iloc[positions]
        count = subset.label.value_counts().reindex(target.index, fill_value=0)
        score = ((count - target).abs() / target).sum()
        candidates.append((score, subset.index))
    return min(candidates, key=lambda item: item[0])[1]


def assign(data: pd.DataFrame, evidence: pd.DataFrame, groups: Groups) -> pd.DataFrame:
    """Preserve official tests when corroborated relatives can be kept separate."""
    data["duplicate_group"] = [groups.find(i) for i in data.index]
    for _, part in data[data.reason == ""].groupby("duplicate_group"):
        if len(part) > 1 and (part.label.nunique() > 1 or part.dataset.nunique() > 1):
            data.loc[part.index, "reason"] = (
                "duplicate class conflict or shared across datasets"
            )
    if not evidence.empty:
        confirmed = set(evidence.loc[evidence.confirmed, "frame"])
        mask = (
            (data.official == "train")
            & data.frame.isin(confirmed)
            & (data.reason == "")
        )
        data.loc[mask, "reason"] = "corroborated source frame in official test"
    eligible = data[data.reason == ""]
    # Group every filename-derived frame for prospective splits. Unresolved cross-
    # folder matches trigger a new grouped split, so a conjecture never drops a crop.
    for _, members in eligible[eligible.frame != ""].groupby("frame"):
        for i in members.index[1:]:
            groups.join(int(members.index[0]), int(i))
    data["group"] = [groups.find(i) for i in data.index]
    data["split"] = "excluded"
    for ds, part in data[data.reason == ""].groupby("dataset"):
        if ds == "pvf":
            test = part[part.official == "test"]
            train = part[part.official == "train"]
            unresolved = set(test.frame) & set(train.frame)
            if not unresolved:
                collided = train[train.group.isin(test.group)]
                data.loc[collided.index, "reason"] = (
                    "verified duplicate of held-out sample"
                )
                train = train[~train.index.isin(collided.index)]
                data.loc[train.index, "split"] = "train"
                data.loc[fold(train, 9), "split"] = "val"
                data.loc[test.index, "split"] = "test"
                continue
            # Restore corroborated relatives too, as the official test is being replaced.
            restore = data[
                (data.dataset == ds)
                & (data.reason == "corroborated source frame in official test")
            ]
            data.loc[restore.index, "reason"] = ""
            part = data[(data.dataset == ds) & (data.reason == "")]
            for _, members in part.groupby("frame"):
                if members.iloc[0].frame:
                    for i in members.index[1:]:
                        groups.join(int(members.index[0]), int(i))
            data["group"] = [groups.find(i) for i in data.index]
            part = data.loc[part.index]
        test_index = fold(part, 10)
        train = part.drop(test_index)
        data.loc[train.index, "split"] = "train"
        data.loc[fold(train, 9), "split"] = "val"
        data.loc[test_index, "split"] = "test"
    used = data[data.split != "excluded"]
    assert used.groupby("group").split.nunique().max() == 1
    assert used.groupby("pixel_sha").split.nunique().max() == 1
    assert not used.path.duplicated().any()
    return data
