"""DINO input format, smoke subsets and receipts for the shared frozen datasets."""

from src.datasets import PVDataset, PreprocessConfig, SOURCES, class_names, read_source, source_datasets
from src.datasets.splits_lock import lock, split_path


CLASS_NAMES = {label: class_names(label) for label in ("binary", "coarse")}


class FrozenCrops(PVDataset):
    """Verified source rows as uncached uint8 crops, with full split fingerprints."""

    def __init__(self, source: str, split: str, preprocess: PreprocessConfig,
                 label: str, smoke_per_class: int | None = None):
        if source not in SOURCES or label not in CLASS_NAMES:
            raise ValueError(f"Unsupported source or shared label: {source}, {label}")
        datasets = source_datasets(source)
        rows = read_source(source, split)
        if not (rows.dataset.isin(datasets) & rows.split.eq(split)).all():
            raise ValueError(f"Unexpected dataset or split in {source}/{split}")
        if smoke_per_class is not None:
            if type(smoke_per_class) is not int or smoke_per_class < 1:
                raise ValueError("smoke_per_class must be a positive integer")
            rows = rows.groupby(["dataset", label], sort=False).head(smoke_per_class)
        super().__init__(source, split, preprocess, label=label, rows=rows,
                         cache=False, normalize_output=False)
        # read_source already verified the full files before any smoke or label filtering.
        files = lock()["files"]
        names = [split_path(dataset, split).name for dataset in datasets]
        self.hashes = {name: files[name]["sha256"] for name in names}
