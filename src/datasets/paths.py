"""Location of the original images.

Split files store image paths relative to the repository, for example
``data/raw/ism/InfraredSolarModules/images/3915.jpg``. By default these resolve under
the repository's ``data/raw``. Set the environment variable ``PV_RAW_DIR`` to a
directory that contains the extracted ``ism/`` and ``pvf/`` folders to read the
images from elsewhere, for example work storage on a cluster. Only the image location
changes; split files, labels and the split lock are always read from the repository.
"""

from __future__ import annotations

import os
from pathlib import Path

from src.common import RAW, ROOT

RAW_ENV = "PV_RAW_DIR"
_RAW_PREFIX = "data/raw/"


def raw_dir() -> Path:
    """``$PV_RAW_DIR`` if set, otherwise ``<repository>/data/raw``. Read on every call."""
    value = os.environ.get(RAW_ENV, "").strip()
    return Path(value).expanduser() if value else RAW


def image_path(path: str) -> Path:
    """File location of an image ``path`` from a split file or the manifest."""
    path = str(path)
    if path.startswith(_RAW_PREFIX):
        return raw_dir() / path[len(_RAW_PREFIX) :]
    return ROOT / path
