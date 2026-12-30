"""Corroborate filename-derived source frames using native GeoTIFF raster grids."""

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_propagation

from src.common import ROOT


def aligned(first: pd.Series, other: pd.Series) -> bool:
    """Check equal CRS, scale and integral pixel offsets along both axes."""
    if not (
        first.epsg == other.epsg
        and np.isclose(first.sx, other.sx, atol=1e-10, rtol=0)
        and np.isclose(first.sy, other.sy, atol=1e-10, rtol=0)
    ):
        return False
    delta = np.array([(other.x - first.x) / first.sx, (other.y - first.y) / first.sy])
    return bool(np.all(np.abs(delta - np.rint(delta)) < 1e-4))


def overlap(a: pd.Series, b: pd.Series) -> tuple[int, int, bool]:
    """Compare overlapping native pixels on the same grid if there is texture."""
    dx = round((b.x - a.x) / a.sx)
    dy = round((a.y - b.y) / a.sy)
    x, y = max(0, dx), max(0, dy)
    w = min(a.width, dx + b.width) - x
    h = min(a.height, dy + b.height) - y
    if w < 3 or h < 3 or w * h < 64:
        return 0, 0, False

    def window(path: str, left: int, top: int) -> tuple[np.ndarray, np.ndarray]:
        with Image.open(ROOT / path) as im:
            image = np.asarray(im.convert("RGB"))
        black = (image == 0).all(axis=2)
        seed = np.zeros_like(black)
        seed[[0, -1], :] = black[[0, -1], :]
        seed[:, [0, -1]] = black[:, [0, -1]]
        exterior = binary_propagation(seed, mask=black)
        region = np.s_[top : top + h, left : left + w]
        return image[region], ~exterior[region]

    left, mask_a = window(a.path, x, y)
    right, mask_b = window(b.path, x - dx, y - dy)
    shared = mask_a & mask_b
    n = int(shared.sum())
    if (
        n < 64
        or np.min([np.max(np.std(im[shared], axis=0)) for im in (left, right)]) < 5
    ):
        return w * h, 0, False
    return w * h, n, bool(np.array_equal(left[shared], right[shared]))


def investigate(data: pd.DataFrame) -> pd.DataFrame:
    """Test each cross-split frame candidate against independent spatial evidence."""
    evidence = []
    groups = data[(data.frame != "") & (data.reason == "")].groupby("frame")
    refs = groups.first().reset_index()
    for frame, group in groups:
        if group.official.nunique() < 2:
            continue
        a = group.iloc[0]
        valid = all(aligned(a, row) for _, row in group.iterrows())
        others = refs[(refs.frame != frame) & (refs.frame.str[:12] == frame[:12])]
        shared = 0
        if valid:
            comparable = others[
                (others.epsg == a.epsg)
                & np.isclose(others.sx, a.sx, rtol=0, atol=1e-10)
                & np.isclose(others.sy, a.sy, rtol=0, atol=1e-10)
            ]
            xy = (comparable[["x", "y"]].to_numpy() - [a.x, a.y]) / [a.sx, a.sy]
            shared = int((np.abs(xy - np.rint(xy)) < 1e-4).all(axis=1).sum())
        train = group[group.official == "train"]
        test = group[group.official == "test"]
        pixels = matches = inconsistent = masked = rectangle = 0
        if valid:
            for _, left in train.iterrows():
                for _, right in test.iterrows():
                    area, count, match = overlap(left, right)
                    rectangle += area
                    masked += int(area > 0 and count == 0)
                    if count:
                        pixels += count
                        matches += int(match)
                        inconsistent += int(not match)
        distinctive = valid and len(others) > 0 and shared == 0
        supported = valid and inconsistent == 0 and (matches > 0 or distinctive)
        evidence.append(
            dict(
                frame=frame,
                train=len(train),
                test=len(test),
                aligned=valid,
                controls=len(others),
                matching_controls=shared,
                overlap_pixels=pixels,
                rectangle_pixels=rectangle,
                masked_or_uninformative_pairs=masked,
                identical_pairs=matches,
                differing_pairs=inconsistent,
                confirmed=supported,
                basis=(
                    "identical textured overlap"
                    if matches and supported
                    else "distinctive native grid and capture ID"
                    if supported
                    else "unresolved"
                ),
                train_paths="|".join(train.path),
                test_paths="|".join(test.path),
            )
        )
    return pd.DataFrame(evidence)
