"""Tests for the dataset foundation: splits, labels, preprocessing and loaders.

Tests marked ``needs_raw`` decode original images and are skipped when they are not
available (``data/raw`` or ``PV_RAW_DIR``).
"""

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.common import PROCESSED, ROOT, read_json
from src.datasets import labels, preprocess as pp, splits_lock
from src.datasets.paths import image_path, raw_dir

HAS_RAW = (raw_dir() / "ism/InfraredSolarModules").exists() and (
    raw_dir() / "pvf/PVF-10/PVF_10_Ori"
).exists()
needs_raw = pytest.mark.skipif(not HAS_RAW, reason="original images not available")


@pytest.fixture(scope="module")
def splits():
    return {
        (ds, sp): splits_lock.read_split(ds, sp)
        for ds in labels.DATASETS
        for sp in labels.SPLITS
    }


# Frozen splits and leakage controls ---------------------------------------------------


def test_all_split_checks_pass():
    failed = [name for name, ok, _ in splits_lock.verify() if not ok]
    assert not failed, failed


def test_lock_counts():
    files = splits_lock.lock()["files"]
    assert {k: v["rows"] for k, v in files.items()} == {
        "manifest.csv": 25579,
        "ism_train.csv": 15997,
        "ism_val.csv": 1999,
        "ism_test.csv": 2002,
        "pvf_train.csv": 2541,
        "pvf_val.csv": 306,
        "pvf_test.csv": 554,
    }


def test_modified_split_is_rejected(monkeypatch):
    real = splits_lock.lock()
    fake = {"files": {k: dict(v, sha256="0" * 64) for k, v in real["files"].items()}}
    monkeypatch.setattr(splits_lock, "lock", lambda: fake)
    with pytest.raises(ValueError, match="frozen splits were modified"):
        splits_lock.read_split("ism", "test")
    assert len(splits_lock.read_split("ism", "test", verify=False)) == 2002


def test_splits_are_disjoint(splits):
    used = pd.concat(splits.values())
    assert used.path.is_unique and used.sample_id.is_unique
    for key in ("group", "pixel_sha"):
        assert used.groupby(key).split.nunique().max() == 1
    pvf = used[used.dataset == "pvf"]
    test_frames = set(pvf[pvf.split == "test"].frame)
    assert not test_frames & set(pvf[pvf.split != "test"].frame)


def test_known_leaks_stay_removed(splits):
    used = set(pd.concat(splits.values()).path)
    for name in ("1448.jpg", "16999.jpg", "DJI_20230227163409_0290_T_000004.tif"):
        assert not any(p.endswith("/" + name) for p in used), name
    manifest = splits_lock.read_manifest()
    removed = manifest[manifest.reason == splits_lock.FROM_OFFICIAL_TEST]
    assert len(removed) == 2178 and not set(removed.path) & used


def test_read_split_is_stable(splits):
    again = splits_lock.read_split("pvf", "val")
    pd.testing.assert_frame_equal(again, splits["pvf", "val"])


# Label harmonization -------------------------------------------------------------------


def test_binary_labels_follow_config(splits):
    config = read_json(ROOT / "configs/labels.json")
    for (ds, _), rows in splits.items():
        expected = rows.native.map(lambda n: config[ds][n][0])
        assert (rows.binary == expected).all()
        assert (rows.binary == rows.label).all()
        assert set(rows.binary[rows.native.isin(["No-Anomaly", "healthy panel"])]) <= {0}


def test_every_native_class_has_a_coarse_entry():
    for ds in labels.DATASETS:
        assert set(labels.COARSE_MAP[ds]) == set(labels.binary_map()[ds])
        for native, group in labels.COARSE_MAP[ds].items():
            healthy = labels.binary_map()[ds][native][0] == 0
            assert (group == "healthy") == healthy


def test_coarse_labels_and_masking(splits):
    for (ds, _), rows in splits.items():
        assert set(rows.coarse) <= {labels.MASKED, *range(len(labels.COARSE_NAMES))}
        assert ((rows.coarse == 0) == (rows.binary == 0)).all()
    pvf = pd.concat([splits["pvf", s] for s in labels.SPLITS])
    assert (pvf[pvf.native == "junction box heat"].coarse == labels.MASKED).all()
    ism = pd.concat([splits["ism", s] for s in labels.SPLITS])
    masked = ism[ism.coarse == labels.MASKED].path.map(labels.ism_file_id)
    assert set(masked) == labels.ISM_CONFLICT_IDS
    assert labels.check_ism_conflicts()


def test_pvf_folder_prefixes_are_not_used_as_labels():
    assert labels.strip_prefix("03Debris cover") == "Debris cover"
    manifest = pd.read_csv(PROCESSED / "manifest.csv")
    pvf = manifest[manifest.dataset == "pvf"]
    # The same class has different folder numbers in the official train and test sets.
    prefixes = pvf.groupby("cls").native.agg(lambda s: set(x[:2] for x in s))
    assert any(len(p) > 1 for p in prefixes)


def test_native_index_is_sorted_name_order(splits):
    rows = splits["pvf", "train"]
    names = labels.native_classes("pvf")
    assert (rows.native_idx.map(names.__getitem__) == rows.native).all()


# Preprocessing (synthetic images, no data needed) --------------------------------------


def gradient(w: int, h: int, mode: str = "RGB") -> Image.Image:
    x = np.linspace(20, 230, w * h * 3).reshape(h, w, 3).astype(np.uint8)
    return Image.fromarray(x).convert(mode)


@pytest.mark.parametrize(
    "colour,channels", [("rgb", 3), ("gray", 1), ("gray3", 3)]
)
@pytest.mark.parametrize("resize", pp.RESIZES)
def test_output_shape(colour, channels, resize):
    cfg = pp.PreprocessConfig(size=96, colour=colour, resize=resize)
    for src in (gradient(30, 70), gradient(90, 40), gradient(24, 40, "L")):
        out = pp.to_uint8(src, cfg)
        assert out.shape == (channels, 96, 96) and out.dtype == np.uint8


def test_portrait_rotation_and_black_padding():
    cfg = pp.PreprocessConfig(size=64)
    out = pp.to_uint8(gradient(80, 40), cfg)  # landscape -> rotated to 40 x 80
    assert out[:, :, :16].max() == 0 and out[:, :, -16:].max() == 0
    assert out[:, :, 20:44].min() > 0
    flat = pp.to_uint8(gradient(80, 40), pp.PreprocessConfig(size=64, portrait=False))
    assert flat[:, 16:48, :].min() > 0  # fit_height: landscape fills the full width


def test_gray_encodings_match_pil_luminance():
    src = gradient(30, 50)
    gray = pp.to_uint8(src, pp.PreprocessConfig(size=50, colour="gray"))
    gray3 = pp.to_uint8(src, pp.PreprocessConfig(size=50, colour="gray3"))
    ref = pp.to_uint8(src.convert("L"), pp.PreprocessConfig(size=50, colour="gray"))
    assert np.array_equal(gray, ref)
    assert np.array_equal(gray3, np.repeat(gray, 3, axis=0))


def test_ism_style_gray_input_as_rgb_replicates_channels():
    out = pp.to_uint8(gradient(24, 40, "L"), pp.preset("default"))
    assert np.array_equal(out[0], out[1]) and np.array_equal(out[1], out[2])


def test_source_resolution_and_native_mode():
    low = pp.to_uint8(gradient(70, 110), pp.preset("ism_resolution", size=80))
    small = gradient(70, 110).resize((24, 40), Image.Resampling.BICUBIC)
    ref = pp.to_uint8(small, pp.PreprocessConfig(size=80))
    assert np.array_equal(low, ref)
    cfg = pp.PreprocessConfig(size=64, resize="native", native_canvas=32)
    out = pp.to_uint8(gradient(10, 20), cfg)
    # Nearest-neighbour enlargement by 2: every value appears in 2 x 2 blocks.
    assert np.array_equal(out[:, ::2, ::2].repeat(2, 1).repeat(2, 2), out)


def test_normalization():
    cfg = pp.PreprocessConfig(colour="gray3")
    x = torch.full((3, 4, 4), 255, dtype=torch.uint8)
    y = pp.to_float(x, cfg)
    expect = (1 - torch.tensor(pp.IMAGENET_MEAN)) / torch.tensor(pp.IMAGENET_STD)
    assert torch.allclose(y[:, 0, 0], expect)
    gray = pp.PreprocessConfig(colour="gray", mean=(0.5,), std=(0.25,))
    assert torch.allclose(pp.to_float(x[:1], gray), torch.full((1, 4, 4), 2.0))
    raw = pp.PreprocessConfig(normalize=False)
    assert torch.equal(pp.to_float(x, raw), torch.ones(3, 4, 4))
    batch = pp.to_float(x.expand(5, 3, 4, 4), cfg)
    assert batch.shape == (5, 3, 4, 4) and torch.allclose(batch[3, :, 1, 1], expect)


def test_invalid_configs_are_rejected():
    with pytest.raises(AssertionError):
        pp.PreprocessConfig(colour="jet")
    with pytest.raises(AssertionError):
        pp.PreprocessConfig(resize="crop")
    with pytest.raises(AssertionError):
        pp.PreprocessConfig(colour="gray", mean=(0.1, 0.2, 0.3), std=(1, 1, 1))


def test_config_round_trip():
    cfg = pp.preset("native128", colour="gray", size=160)
    assert pp.PreprocessConfig.from_dict(cfg.to_dict()) == cfg
    assert set(pp.PRESETS) == {"default", "gray", "gray3", "ism_resolution", "native128"}


def test_augment_is_seeded_and_keeps_gray():
    x = torch.from_numpy(np.stack([pp.to_uint8(gradient(30, 60), pp.preset("gray3"))] * 4))
    a = pp.augment(x, generator=torch.Generator().manual_seed(1))
    b = pp.augment(x, generator=torch.Generator().manual_seed(1))
    assert torch.equal(a, b) and a.dtype == torch.float32
    assert 0 <= a.min() and a.max() <= 1
    assert torch.equal(a[:, 0], a[:, 1]) and torch.equal(a[:, 1], a[:, 2])
    single = pp.augment(x[0], generator=torch.Generator().manual_seed(1))
    assert single.shape == x[0].shape


def test_disabled_augment_is_identity():
    x = torch.from_numpy(pp.to_uint8(gradient(30, 60), pp.preset("default")))
    y = pp.augment(x, pp.NO_AUGMENT)
    assert torch.allclose(y, x.float() / 255, atol=1e-5)


# Dataset and loader (original images) -------------------------------------------------


@needs_raw
def test_pixel_hashes_of_a_sample(splits):
    rows = splits["pvf", "test"].head(20)
    for row in rows.itertuples():
        with Image.open(image_path(row.path)) as im:
            rgb = np.asarray(im.convert("RGB"))
        import hashlib

        h = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
        assert h == row.pixel_sha


@needs_raw
@pytest.mark.parametrize("ds", labels.DATASETS)
def test_dataset_items(ds, splits):
    from src.datasets import PVDataset

    rows = splits[ds, "val"].head(16)
    cfg = pp.preset("gray3", size=64)
    cached = PVDataset(ds, "val", cfg, rows=rows)
    lazy = PVDataset(ds, "val", cfg, rows=rows, cache=False)
    assert len(cached) == 16
    x, y = cached[3]
    assert x.shape == (3, 64, 64) and x.dtype == torch.float32
    assert int(y) == rows.binary.iloc[3]
    assert torch.equal(x, lazy[3][0])
    raw = PVDataset(ds, "val", cfg, rows=rows, normalize_output=False, return_index=True)
    xr, _, i = raw[3]
    assert xr.dtype == torch.uint8 and i == 3


@needs_raw
def test_coarse_dataset_drops_masked_rows():
    from src.datasets import PVDataset

    full = splits_lock.read_split("pvf", "val")
    ds = PVDataset("pvf", "val", pp.preset("gray", size=32), label="coarse", cache=False)
    assert len(ds) == int((full.coarse != labels.MASKED).sum()) < len(full)
    assert labels.MASKED not in ds.class_counts()


@needs_raw
def test_loader_is_reproducible(splits):
    from src.datasets import PVDataset, make_loader

    rows = splits["pvf", "train"].head(24)
    data = PVDataset("pvf", "train", pp.preset("default", size=48), rows=rows,
                     augment=pp.AugmentConfig())

    def first_batch():
        torch.manual_seed(0)
        return next(iter(make_loader(data, batch_size=8, train=True, seed=7)))

    (xa, ya), (xb, yb) = first_batch(), first_batch()
    assert torch.equal(xa, xb) and torch.equal(ya, yb)
    plain = PVDataset("pvf", "train", pp.preset("gray", size=16), rows=rows)
    _, ys = next(iter(make_loader(plain, batch_size=24)))
    assert ys.tolist() == rows.binary.tolist()  # evaluation loaders keep row order
