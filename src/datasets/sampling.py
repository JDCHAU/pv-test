"""Training-time dataset sampling for individual and combined sources.

``make_loader(..., train=True, sampling=...)`` accepts:

* ``"proportional"`` (default): every training crop once per epoch, in random order.
  Each dataset contributes in proportion to its size; in the combined training split
  that is 15,997 ISM and 2,541 PVF-10 crops (86.3 % and 13.7 %).
* ``"balanced"``: equal shares per dataset.
* a mapping of relative weights, e.g. ``{"ism": 0.7, "pvf": 0.3}``; the weights are
  normalized and must name exactly the datasets present.

A non-proportional epoch draws ``num_samples * share`` crops from each dataset, rounded
so that the counts add up to ``num_samples`` (default: the dataset length). Within a
dataset, crops are drawn
without repetition until all have been used, then reshuffled. An oversampled dataset
therefore shows every crop ``floor`` or ``ceil`` of ``draws / size`` times, and an
undersampled dataset shows each drawn crop once.

Validation and test data are never resampled: ``make_loader`` refuses a
non-proportional sampler when ``train=False``.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping

import numpy as np
import torch
from torch.utils.data import Sampler

SAMPLING = ("proportional", "balanced")


def dataset_shares(
    datasets: Iterable[str], sampling: str | Mapping[str, float] = "proportional"
) -> dict[str, float]:
    """Expected fraction of each dataset per training epoch.

    ``datasets`` holds one dataset name per item, e.g. ``PVDataset.rows.dataset``.
    """
    names = [str(d) for d in datasets]
    if not names:
        raise ValueError("no items to sample")
    counts = Counter(names)
    present = list(dict.fromkeys(names))
    if isinstance(sampling, Mapping):
        if set(sampling) != set(present):
            raise ValueError(f"shares must name exactly the datasets present: {present}")
        weights = {d: float(sampling[d]) for d in present}
        if not all(math.isfinite(w) and w > 0 for w in weights.values()):
            raise ValueError("dataset shares must be positive and finite")
    elif sampling == "proportional":
        weights = {d: float(counts[d]) for d in present}
    elif sampling == "balanced":
        weights = {d: 1.0 for d in present}
    else:
        raise ValueError(
            f"sampling must be one of {SAMPLING} or a mapping dataset -> share, "
            f"got {sampling!r}"
        )
    total = sum(weights.values())
    return {d: w / total for d, w in weights.items()}


def _allocate(total: int, shares: dict[str, float]) -> dict[str, int]:
    """Split ``total`` draws by ``shares`` (largest remainder, ties in dataset order)."""
    exact = {d: total * s for d, s in shares.items()}
    counts = {d: math.floor(v) for d, v in exact.items()}
    left = total - sum(counts.values())
    for d in sorted(exact, key=lambda d: counts[d] - exact[d])[:left]:
        counts[d] += 1
    return counts


class DatasetBalancedSampler(Sampler[int]):
    """Draws a fixed number of items from each dataset in every epoch.

    Args:
        datasets: one dataset name per item, e.g. ``PVDataset.rows.dataset``.
        shares: ``"balanced"``, ``"proportional"`` or a mapping of relative weights.
        num_samples: items per epoch; defaults to the number of items.
        seed: seeds the sampler's own generator. Successive epochs differ, and the
            same seed reproduces the same sequence of epochs.
    """

    def __init__(
        self,
        datasets: Iterable[str],
        shares: str | Mapping[str, float] = "balanced",
        num_samples: int | None = None,
        seed: int = 0,
    ):
        super().__init__()
        names = np.asarray([str(d) for d in datasets])
        self.shares = dataset_shares(names, shares)
        self.num_samples = len(names) if num_samples is None else int(num_samples)
        if self.num_samples < 1:
            raise ValueError("num_samples must be positive")
        self.counts = _allocate(self.num_samples, self.shares)
        self.indices = {d: torch.from_numpy(np.flatnonzero(names == d)) for d in self.shares}
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        g = self.generator
        draws = []
        for d, count in self.counts.items():
            pool = self.indices[d]
            full, rest = divmod(count, len(pool))
            draws += [pool[torch.randperm(len(pool), generator=g)] for _ in range(full)]
            if rest:
                draws.append(pool[torch.randperm(len(pool), generator=g)[:rest]])
        order = torch.cat(draws)
        yield from order[torch.randperm(len(order), generator=g)].tolist()


def dataset_column(data) -> list[str]:
    """Dataset name of every item of ``data`` (``PVDataset`` or any dataset with ``rows``)."""
    rows = getattr(data, "rows", None)
    if rows is None or "dataset" not in rows:
        raise TypeError("dataset sampling needs a dataset with a rows['dataset'] column")
    if len(rows) != len(data):
        raise ValueError("rows and dataset length differ")
    return rows["dataset"].tolist()
