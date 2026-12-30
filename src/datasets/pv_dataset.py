"""PyTorch dataset and loader for the frozen ISM and PVF-10 splits.

The dataset returns preprocessed image tensors and one label per crop. It does not
depend on any model, loss or evaluation code. Metadata for every item (dataset,
sample ID, path, native class, category, coarse group, split, source frame) is
available in ``dataset.rows`` at the same position.

The source is ``"ism"``, ``"pvf"`` or ``"combined"``. A combined split holds the ISM
rows and then the PVF-10 rows of the same split (``read_source``).

Example::

    from src.datasets import PVDataset, make_loader, preset, AugmentConfig

    train = PVDataset("combined", "train", preset("gray3"), augment=AugmentConfig())
    test = PVDataset("ism", "test", preset("gray3"))
    for images, labels in make_loader(train, batch_size=64, train=True):
        ...
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.datasets.labels import DATASETS, MASKED, class_names, source_datasets
from src.datasets.paths import image_path
from src.datasets.preprocess import (
    AugmentConfig,
    PreprocessConfig,
    augment,
    load_image,
    to_float,
)
from src.datasets.sampling import DatasetBalancedSampler, dataset_column
from src.datasets.splits_lock import read_source

LABELS = ("binary", "coarse", "native_idx")


def _decode(args: tuple[str, PreprocessConfig]) -> np.ndarray:
    path, cfg = args
    return load_image(image_path(path), cfg)


def decode_all(
    paths: list[str], cfg: PreprocessConfig, processes: int = 0
) -> torch.Tensor:
    """Decode ``paths`` into one ``uint8`` tensor ``[N, C, size, size]``."""
    jobs = [(p, cfg) for p in paths]
    if processes > 1:
        with ProcessPoolExecutor(processes) as pool:
            arrays = list(pool.map(_decode, jobs, chunksize=64))
    else:
        arrays = [_decode(job) for job in jobs]
    return torch.from_numpy(np.stack(arrays))


class PVDataset(Dataset):
    """One frozen split of ISM, PVF-10 or both combined.

    Args:
        dataset: training source, ``"ism"``, ``"pvf"`` or ``"combined"``.
        split: ``"train"``, ``"val"`` or ``"test"``.
        preprocess: geometry, colour encoding and normalization.
        augment: training augmentation; ``None`` disables it.
        label: ``"binary"`` (0 healthy, 1 anomaly), ``"coarse"`` (five shared groups)
            or ``"native_idx"`` (dataset-specific class index, single dataset only).
        rows: optional subset of ``read_source(dataset, split)`` rows to use instead.
        cache: decode all images once into memory as ``uint8``. Recommended: the
            full ISM and PVF-10 splits need about 3.8 GB at 224 px and 3 channels.
        processes: worker processes for decoding the cache.
        drop_masked: drop rows whose label is ``-1``. Defaults to ``True`` for
            ``label="coarse"``.
        normalize_output: return normalized ``float32``. ``False`` returns ``uint8``
            without augmentation, for pipelines that augment and normalize batches
            on the device with ``augment`` and ``to_float``.
        return_index: also return the row position, to join predictions with ``rows``.

    Attributes besides ``rows``: ``datasets`` (datasets present, in ``DATASETS``
    order), ``classes`` (class names in label-index order), ``targets``, ``paths``
    and ``images`` (the ``uint8`` cache or ``None``).
    """

    def __init__(
        self,
        dataset: str,
        split: str,
        preprocess: PreprocessConfig = PreprocessConfig(),
        augment: AugmentConfig | None = None,
        label: str = "binary",
        rows: pd.DataFrame | None = None,
        cache: bool = True,
        processes: int = 0,
        drop_masked: bool | None = None,
        normalize_output: bool = True,
        return_index: bool = False,
    ):
        assert label in LABELS, f"label must be one of {LABELS}"
        sources = source_datasets(dataset)
        rows = read_source(dataset, split) if rows is None else rows
        if drop_masked is None:
            drop_masked = label == "coarse"
        if drop_masked:
            rows = rows[rows[label] != MASKED]
        self.rows = rows.reset_index(drop=True)
        present = set(self.rows["dataset"]) if "dataset" in self.rows else set()
        self.datasets = tuple(d for d in DATASETS if d in present) or sources
        if label == "native_idx" and len(self.datasets) > 1:
            raise ValueError(
                "native_idx is dataset-specific and cannot be pooled across datasets; "
                "use label='binary' or 'coarse' for combined data"
            )
        self.classes = class_names(label, self.datasets[0])
        self.dataset, self.split, self.label = dataset, split, label
        self.preprocess, self.augment = preprocess, augment
        self.normalize_output, self.return_index = normalize_output, return_index
        self.targets = torch.as_tensor(self.rows[label].to_numpy(), dtype=torch.long)
        self.paths = self.rows.path.tolist()
        self.images = decode_all(self.paths, preprocess, processes) if cache else None

    def __len__(self) -> int:
        return len(self.paths)

    def image_uint8(self, index: int) -> torch.Tensor:
        if self.images is not None:
            return self.images[index]
        return torch.from_numpy(load_image(image_path(self.paths[index]), self.preprocess))

    def __getitem__(self, index: int):
        x = self.image_uint8(index)
        if self.normalize_output:
            if self.augment is not None:
                x = augment(x, self.augment)
            x = to_float(x, self.preprocess)
        y = self.targets[index]
        return (x, y, index) if self.return_index else (x, y)

    def class_counts(self) -> dict[int, int]:
        return {int(k): int(v) for k, v in self.rows[self.label].value_counts().sort_index().items()}


def make_loader(
    dataset: Dataset,
    batch_size: int = 64,
    train: bool = False,
    seed: int = 0,
    num_workers: int = 0,
    drop_last: bool = False,
    sampling: str | Mapping[str, float] = "proportional",
    num_samples: int | None = None,
) -> DataLoader:
    """Seeded loader. ``train=True`` shuffles; evaluation keeps the row order.

    With ``num_workers=0`` augmentation draws from the global torch RNG, so call
    ``torch.manual_seed`` once for reproducible augmentation. With workers, the
    seeded generator also fixes each worker's seed.

    ``sampling`` applies to training loaders (see ``src.datasets.sampling``):
    ``"proportional"`` (default) uses every crop once per epoch; ``"balanced"`` or a
    mapping such as ``{"ism": 0.7, "pvf": 0.3}`` draws ``num_samples`` crops per epoch
    (default: ``len(dataset)``) with those dataset shares. Needs ``dataset.rows``.
    """
    sampler = None
    if sampling == "proportional":
        if num_samples is not None:
            raise ValueError("num_samples applies to non-proportional sampling only")
    else:
        if not train:
            raise ValueError(
                "dataset-balanced sampling is for training loaders only; validation "
                "and test loaders use every row once, in order"
            )
        sampler = DatasetBalancedSampler(dataset_column(dataset), sampling, num_samples, seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train and sampler is None,
        sampler=sampler,
        drop_last=drop_last and train,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed),
        persistent_workers=num_workers > 0,
    )
