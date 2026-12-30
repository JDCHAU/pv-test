"""Dataset foundation for ISM and PVF-10: frozen splits, labels and preprocessing.

Training sources are ``"ism"``, ``"pvf"`` and ``"combined"`` (both, split by split).
Public names are imported lazily, so importing a submodule such as
``src.datasets.inventory`` does not load torch.
"""

from importlib import import_module

_EXPORTS = {
    "labels": (
        "BINARY_NAMES",
        "COARSE_NAMES",
        "DATASETS",
        "MASKED",
        "SOURCES",
        "SPLITS",
        "class_names",
        "native_classes",
        "source_datasets",
    ),
    "paths": ("image_path", "raw_dir"),
    "preprocess": (
        "PRESETS",
        "AugmentConfig",
        "PreprocessConfig",
        "augment",
        "preset",
        "to_float",
        "to_uint8",
    ),
    "pv_dataset": ("PVDataset", "decode_all", "make_loader"),
    "sampling": ("SAMPLING", "DatasetBalancedSampler", "dataset_shares"),
    "splits_lock": ("read_source", "read_split", "verify"),
}
_WHERE = {name: module for module, names in _EXPORTS.items() for name in names}
__all__ = sorted(_WHERE)


def __getattr__(name: str):
    if name not in _WHERE:
        raise AttributeError(f"module 'src.datasets' has no attribute {name!r}")
    return getattr(import_module(f"src.datasets.{_WHERE[name]}"), name)
