# Dataset foundation: ISM and PVF-10

This document describes the dataset layer for cross-dataset photovoltaic anomaly
classification with **ISM** (Raptor Maps InfraredSolarModules) and **PVF-10**. It
covers acquisition, the frozen splits and their leakage controls, label
harmonization, configurable preprocessing, PyTorch loaders, the combined ISM + PVF-10
training source and the measured domain shift. The layer has no dependency on any
model, loss or evaluation method.

## Contents

1. [Repository structure](#1-repository-structure)
2. [Dependencies](#2-dependencies)
3. [Acquisition and preparation](#3-acquisition-and-preparation)
4. [Frozen splits and leakage controls](#4-frozen-splits-and-leakage-controls)
5. [Labels](#5-labels)
6. [Preprocessing configurations](#6-preprocessing-configurations)
7. [Usage](#7-usage)
8. [Combined ISM + PVF-10 source](#8-combined-ism--pvf-10-source)
9. [Domain shift](#9-domain-shift)
10. [Verification](#10-verification)
11. [Limitations](#11-limitations)

## 1. Repository structure

Dataset-related files:

```
configs/
  labels.json              native class -> [binary label, category]
  pvf_aliases.json         PVF folder names -> class names (train and test folders differ)
  splits.lock.json         SHA-256 and class counts of the frozen split files
data/
  raw/                     downloaded archives and extracted originals (not in Git)
  processed/
    manifest.csv           every original crop: labels, groups, split, exclusion reason
    {ism,pvf}_{train,val,test}.csv   the six frozen split files
docs/
  DATASET.md               this document
  DOMAIN_SHIFT.md          domain-shift analysis
  domain_shift/            generated tables (CSV, Markdown) and figures
outputs/statistics/        audit evidence: inventory, duplicates, frame evidence, exclusions
scripts/
  fetch.py                 download and verify the pinned releases
  audit.py                 decode, audit and write the manifests and split files
  verify_splits.py         check fingerprints and leakage controls
  domain_shift.py          regenerate docs/domain_shift
src/datasets/
  release.py, inventory.py, frames.py, splits.py, report.py   audit and split construction
  labels.py                binary, native, category and coarse labels; training sources
  splits_lock.py           read frozen splits and sources, fingerprint and leakage checks
  preprocess.py            PreprocessConfig, AugmentConfig, presets, transforms
  pv_dataset.py            PVDataset and make_loader
  sampling.py              proportional and dataset-balanced training sampling
  paths.py                 image location (data/raw or PV_RAW_DIR)
  domain_shift.py          domain-shift statistics
tests/test_datasets.py     tests for splits, labels, preprocessing and loaders
tests/test_combined.py     tests for combined sources, label pooling, sampling and paths
```

`src/datasets/loader.py` is a separate, fixed-configuration loader driven by
`configs/experiments.json`. It is unchanged. New code should use `PVDataset`.

## 2. Dependencies

Python 3.12 with the pinned versions in `requirements.txt` (torch 2.7.1,
torchvision 0.22.1, numpy, pandas, scipy, scikit-learn, Pillow, matplotlib,
tabulate, pytest). Install the torch wheel for your platform first, then the rest:

```bash
python -m venv .venv
.venv/bin/python -m pip install torch==2.7.1 torchvision==0.22.1   # pick the CUDA/CPU index for your machine
.venv/bin/python -m pip install -r requirements.txt
```

On Windows use `.venv\Scripts\python.exe`. The dataset layer runs on CPU; tensors can
be moved to CUDA or Apple MPS by the consumer.

## 3. Acquisition and preparation

```bash
python scripts/fetch.py          # download, verify SHA-256 and ZIP CRCs, extract to data/raw
python -m scripts.verify_splits  # confirm the frozen splits (no images needed)
python -m scripts.verify_splits --images   # also decode every image and compare pixel hashes
```

| Dataset | Pinned revision | Archive SHA-256 | Local path |
|---|---|---|---|
| ISM | `88e2d1f` (RaptorMaps/InfraredSolarModules) | `b82c706b…5b5e` | `data/raw/ism/2020-02-14_InfraredSolarModules.zip` |
| PVF-10 | `bcd83ff` (wangbobby1026/PVF-Dataset) | `5bbedd95…9189` | `data/raw/pvf/PVF-10.zip` |

If an automatic download fails, place the official file at the local path and run
`scripts/fetch.py` again; it verifies the hash before extracting. Only the PVF-10
original TIFFs (`PVF_10_Ori`) are used. The resized PVF variants in the archive are
not used.

`python -m scripts.audit` rebuilds `data/processed` and `outputs/statistics` from the
originals. The audit is deterministic: rebuilding from the pinned archives reproduces
every split file byte for byte (see [Verification](#10-verification)). The frozen
files are committed, so a rebuild is only needed to re-derive them.

**Image location.** Split files store paths such as
`data/raw/ism/InfraredSolarModules/images/3915.jpg`. The loaders, `verify_splits
--images` and the domain-shift script read them from the repository's `data/raw`
unless the environment variable `PV_RAW_DIR` names another directory with the same
`ism/` and `pvf/` layout, e.g. on a cluster:

```bash
export PV_RAW_DIR=/path/to/work/raw        # contains ism/ and pvf/ as extracted by fetch.py
python -m scripts.verify_splits --images   # confirms every image at that location
```

Split files, labels and the lock are always read from the repository. `fetch.py`
and `audit.py` write to and read from `data/raw`; a symbolic link from `data/raw` to
the shared directory works for them as well.

Licences: ISM carries the Raptor Maps MIT notice. PVF-10 is licensed for
non-commercial PV fault research and requires citation of Wang et al., *Applied
Energy* 2024, <https://doi.org/10.1016/j.apenergy.2024.124187>. Images are not
committed to this repository.

## 4. Frozen splits and leakage controls

| Dataset | Split | Crops | Healthy | Anomaly |
|---|---|---:|---:|---:|
| ISM | train | 15,997 | 7,995 | 8,002 |
| ISM | val | 1,999 | 1,003 | 996 |
| ISM | test | 2,002 | 1,001 | 1,001 |
| PVF-10 | train | 2,541 | 783 | 1,758 |
| PVF-10 | val | 306 | 100 | 206 |
| PVF-10 | test | 554 | 151 | 403 |

Excluded: 2 ISM crops and 2,178 PVF-10 crops (`outputs/statistics/exclusions.csv`).

**How the splits were built** (`src/datasets/splits.py`)

- **Grouping.** Crops with identical decoded pixels are joined into one group.
  Perceptual-hash candidates (64-bit DCT hash, distance ≤ 1) are joined only after a
  native-pixel check (same size, textured, maximum channel difference ≤ 2, mean ≤ 0.25).
  PVF-10 crops are also grouped by source frame, parsed from the file name
  (`DJI_<timestamp>_<frame>_T`). A group never spans two splits.
- **ISM.** ISM has no official partition. A group-stratified 10 % test fold and a
  1/9 validation fold of the remainder are drawn with `StratifiedGroupKFold`
  (seed 42), choosing the fold whose class counts are closest to the target.
- **PVF-10.** The official test folder (554 crops) is kept unchanged as the test set.
  Train and validation come from the official train folder; validation is a
  group-stratified 1/9 fold.

**Leakage corrections**

| Issue | Evidence | Correction |
|---|---|---|
| 396 PVF-10 source frames occur in both the official train and test folders | Same capture ID plus matching native GeoTIFF grid (CRS, pixel scale, integral offset) with no other same-day frame on that grid; one frame also shares 5,400 identical textured pixels between a train and a test crop (`outputs/statistics/pvf_frame_evidence.csv`) | The 2,178 official-train crops of these frames are excluded; the official test set is kept |
| PVF-10 train crop `DJI_20230227163409_0290_T_000004` is pixel-identical to test crop `…_000008` | identical decoded RGB | removed with its frame (above) |
| ISM `1448.jpg` (Diode) and `16999.jpg` (No-Anomaly) are near-identical | max. difference 2/255, mean 0.205/255 | both excluded (binary label conflict) |
| 22 ISM groups of pixel-identical crops | identical decoded pixels | each group kept inside one split |
| 6 of those ISM pairs carry different anomaly classes | identical pixels, different native label, same binary label | kept for the binary task; masked (`coarse = -1`) for the coarse task |

**Freezing.** `configs/splits.lock.json` stores the SHA-256 and class counts of the
manifest and the six split files. `read_split` raises `ValueError` if a file differs
from the lock, so every component reads the same rows. It opens only the requested
split file, the lock and `configs/labels.json`, so loading training or validation
data never opens the manifest or a test file. `.gitattributes` fixes the
line endings (CRLF) of the split files, so the hashes are identical on every
checkout. After an intentional re-split, regenerate the lock with
`python -c "from src.datasets.splits_lock import write_lock; write_lock()"`.

## 5. Labels

`read_split` and `PVDataset.rows` provide these columns (plus the manifest columns
`path`, `frame`, `group`, `pixel_sha`, `official`, `split`):

| Column | Meaning |
|---|---|
| `sample_id` | `"<dataset>:<path>"`, unique across both datasets |
| `native` | dataset class name; PVF folder prefixes removed (train and test folders number classes differently, so classes are matched by name) |
| `native_idx` | position of `native` in `native_classes(dataset)` (sorted names) |
| `binary` | 0 healthy, 1 anomaly (`configs/labels.json`) |
| `category` | descriptive group from `configs/labels.json` (thermal symptom, electrical finding, external condition, physical damage, …) |
| `coarse` | shared five-group label (below), or -1 if masked |

Coarse groups shared by both datasets:

| Index | Group | ISM classes | PVF-10 classes |
|---:|---|---|---|
| 0 | healthy | No-Anomaly | healthy panel |
| 1 | cell | Cell, Cell-Multi, Hot-Spot, Hot-Spot-Multi | hot cell |
| 2 | electrical | Diode, Diode-Multi, Offline-Module | substring open circuit, short circuit panel, string short circuit |
| 3 | external | Shadowing, Vegetation, Soiling | shadow, Debris cover, bottom dirt |
| 4 | damage | Cracking | break |
| -1 | masked | the 12 ISM crops of the six class-conflict pairs | junction box heat |

`binary` is the primary cross-dataset label. `coarse` is an approximate taxonomy
for five-class experiments; see [Domain shift](#9-domain-shift) for where the class
definitions differ.

`binary` and `coarse` indices mean the same class in both datasets and can be pooled.
`native_idx` is dataset-specific: ISM has 12 native classes and PVF-10 has 10, and
the same index names different classes. `class_names(label, dataset)` returns the
names in index order and raises `ValueError` for `native_idx` without a single
dataset; `PVDataset` refuses `label="native_idx"` for rows of both datasets.

## 6. Preprocessing configurations

`PreprocessConfig` (in `src/datasets/preprocess.py`) controls every image property.
It is a frozen dataclass, so it can be stored with an experiment
(`cfg.to_dict()`, `PreprocessConfig.from_dict(d)`).

| Field | Default | Options |
|---|---|---|
| `size` | 224 | output side length in pixels |
| `colour` | `"rgb"` | `"rgb"`: PVF-10 false colour as stored, ISM gray replicated to 3 channels; `"gray"`: 1 luminance channel (PVF via ITU-R 601-2); `"gray3"`: luminance replicated to 3 channels |
| `resize` | `"fit_height"` | `"fit_height"`: scale to full height, keep aspect, centre on black; `"fit_longest"`: scale the longer side, pad both axes; `"stretch"`: ignore aspect; `"native"`: never upscale, pad on a `native_canvas` square, then enlarge with nearest neighbour |
| `portrait` | `True` | rotate landscape crops by 90° first |
| `interpolation` | `"bicubic"` | `"nearest"`, `"bilinear"`, `"bicubic"`, `"lanczos"` |
| `source_resolution` | `None` | `(w, h)` to downsample before resizing, e.g. `(24, 40)` = ISM native size |
| `native_canvas` | 128 | canvas for `resize="native"` |
| `normalize` | `True` | `False` returns values in 0..1 |
| `mean`, `std` | `None` | one value per output channel; `None` = ImageNet statistics (channel average for `"gray"`) |

Presets (`preset(name, **overrides)`):

| Preset | Settings | Purpose |
|---|---|---|
| `default` | 224, `rgb`, `fit_height`, portrait, bicubic | false-colour PVF-10, replicated ISM |
| `gray` | as default, `colour="gray"` | single-channel input |
| `gray3` | as default, `colour="gray3"` | matched grayscale encoding for 3-channel backbones |
| `ism_resolution` | as default, `source_resolution=(24, 40)` | removes the resolution gap by degrading PVF-10 to the ISM size |
| `native128` | `resize="native"`, canvas 128 | no interpolated upscaling |

Black padding is added before normalization, so it maps to the normalized value of 0.

`AugmentConfig` (training only) applies per-sample random horizontal flip,
vertical flip and 180° rotation (each p = 0.5), translation up to 10 %, scale
0.9–1.1, brightness and contrast ×0.9–1.1. Every field is configurable;
`NO_AUGMENT` disables everything. All channels receive the same transform, so a
grayscale input stays grayscale. Augmentation runs on 0..1 values before
normalization, either per item inside `PVDataset` or per batch on the device with
`augment(batch, cfg, generator)`.

## 7. Usage

Data frames only:

```python
from src.datasets import read_split

test = read_split("pvf", "test")          # verified against splits.lock.json
test.groupby("native").binary.agg(["size", "first"])
```

PyTorch training and cross-dataset evaluation:

```python
import torch
from src.datasets import PVDataset, make_loader, preset, AugmentConfig

cfg = preset("gray3", size=224)
train = PVDataset("ism", "train", cfg, augment=AugmentConfig())
val = PVDataset("ism", "val", cfg)
target = PVDataset("pvf", "test", cfg)           # same encoding for the other domain

torch.manual_seed(0)                             # reproducible augmentation
for images, labels in make_loader(train, batch_size=128, train=True, seed=0):
    ...                                          # images: float32 [B, 3, 224, 224]

for images, labels in make_loader(target, batch_size=256):
    ...                                          # row order = target.rows
```

Other labels and subsets:

```python
coarse = PVDataset("pvf", "train", cfg, label="coarse")   # masked rows dropped
rows = read_split("pvf", "test")
no_external = PVDataset("pvf", "test", cfg, rows=rows[rows.coarse != 3])
indexed = PVDataset("pvf", "test", cfg, return_index=True)   # (x, y, row index)
```

Device-side pipeline (decode once, augment and normalize batches on the GPU):

```python
from src.datasets import augment, to_float

data = PVDataset("pvf", "train", cfg, normalize_output=False)   # uint8 cache
x = data.images[idx].to(device)                                  # [B, C, H, W] uint8
x = to_float(augment(x, AugmentConfig(), generator=g), cfg)
```

`PVDataset(cache=True)` (default) decodes the split once into a `uint8` tensor; all
six splits at 224 px and 3 channels need about 3.8 GB of RAM. Use `cache=False` to
decode on the fly, and `processes=N` to decode the cache in parallel. With an
in-memory cache, `num_workers=0` is usually fastest.

## 8. Combined ISM + PVF-10 source

`PVDataset`, `read_source` and `make_loader` accept three training sources:
`"ism"`, `"pvf"` and `"combined"`. A combined split joins the frozen ISM and PVF-10
files of the same split (train with train, validation with validation, test with
test). No row, label or split assignment changes.

| Split | ISM | PVF-10 | Combined | Healthy | Anomaly | PVF-10 share | Coarse rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 15,997 | 2,541 | 18,538 | 8,778 | 9,760 | 13.7 % | 18,251 |
| val | 1,999 | 306 | 2,305 | 1,103 | 1,202 | 13.3 % | 2,266 |
| test | 2,002 | 554 | 2,556 | 1,152 | 1,404 | 21.7 % | 2,472 |

*Coarse rows* excludes the masked crops (`coarse = -1`) that `label="coarse"` drops.

```python
from src.datasets import AugmentConfig, PVDataset, make_loader, preset, read_source

cfg = preset("gray3")                                   # one encoding for both datasets
rows = read_source("combined", "train")                 # ISM rows, then PVF-10 rows
train = PVDataset("combined", "train", cfg, augment=AugmentConfig())
val = PVDataset("combined", "val", cfg)

loader = make_loader(train, batch_size=128, train=True, seed=0)          # proportional
balanced = make_loader(train, batch_size=128, train=True, seed=0, sampling="balanced")
mixture = make_loader(train, batch_size=128, train=True, seed=0,
                      sampling={"ism": 0.7, "pvf": 0.3}, num_samples=20_000)

per_dataset = {ds: PVDataset(ds, "test", cfg) for ds in ("ism", "pvf")}
pooled = PVDataset("combined", "test", cfg, return_index=True)  # (x, y, row index)
pooled.rows.groupby("dataset").size()                           # ism 2002, pvf 554
```

**Metadata.** Every column of the individual splits is kept: `dataset`, `sample_id`,
`path`, `native`, `category`, `binary`, `coarse`, `frame`, `group`, `split` and the
rest. Predictions in row order can therefore be scored per dataset
(`rows.dataset`) and pooled. The ISM and PVF-10 parts of a combined frame are
identical to `read_split("ism", split)` and `read_split("pvf", split)` after
`reset_index(drop=True)`.
`PVDataset.datasets` lists the datasets present and `PVDataset.classes` the class
names in label-index order.

**Labels.** `binary` (primary task) and `coarse` (five-class extension) are pooled
with the same class indices in both datasets. `native_idx` is refused for combined
data (Section 5).

**Training sampling** (`make_loader(..., train=True, sampling=...)`):

| `sampling` | One epoch of the combined training split (18,538 draws) |
|---|---|
| `"proportional"` (default) | every crop once: 15,997 ISM (86.3 %) and 2,541 PVF-10 (13.7 %) |
| `"balanced"` | 9,269 ISM crops, each at most once, and 9,269 PVF-10 draws, each crop 3 or 4 times |
| `{"ism": a, "pvf": b}` | `num_samples` draws split by the normalized weights `a` and `b` |

Sample-proportional sampling is the default for combined training; dataset-balanced
sampling and custom weights are optional. `num_samples` sets the epoch length for non-proportional
sampling (default: the dataset length). Within a dataset, crops are drawn without
repetition until all have been used. Sampling is seeded by `seed`: the same seed
reproduces the same sequence of epochs, and successive epochs differ. For custom
loaders, use `DatasetBalancedSampler(rows.dataset, shares, num_samples, seed)`.

Balanced sampling is for training only. `make_loader(..., train=False)` raises
`ValueError` for any non-proportional setting, so validation and test data are always
used once, in row order.

**Compatibility.** Calls with `"ism"` or `"pvf"` and the existing arguments behave as
before, and `make_loader` defaults to the previous shuffling. `read_source("combined",
split)` equals `pd.concat([read_split("ism", split), read_split("pvf", split)],
ignore_index=True)`, so code that concatenates the per-dataset splits itself
receives identical rows.

## 9. Domain shift

Summary (details, figures and tables in [DOMAIN_SHIFT.md](DOMAIN_SHIFT.md)):

| Property | ISM | PVF-10 |
|---|---|---|
| Crops in frozen splits | 19,998 | 3,401 |
| Native size | always 24 × 40 px | 1,402 sizes, median 70 × 82 px (20–169 × 26–211) |
| Upscaling to 224 px | 5.6× | median 2.4× |
| Orientation | portrait only | 32 % landscape, many rotated crops with black corners |
| Encoding | 8-bit grayscale JPEG | 8-bit false-colour RGB TIFF (median 2,363 colours per crop) |
| Black fill | none | 20 % of pixels on average |
| Anomaly share | 50 % in every split | 67–73 % |
| Native classes | 12 | 10 |

## 10. Verification

| Check | Result |
|---|---|
| `python -m scripts.verify_splits --images` | 33 of 33 checks pass; 23,399 decoded images match their manifest pixel hashes |
| Rebuild of all split files from the pinned archives (`python -m scripts.audit` in a clean copy) | all seven files byte-identical to the frozen versions |
| `pytest tests/test_datasets.py tests/test_combined.py` | all tests pass; tests that need the original images are skipped when they are absent |

`verify_splits` checks: file fingerprints; agreement of the split files with the
manifest; combined split sizes and unique sample IDs; unique paths; no duplicate
group or pixel hash across splits or datasets; no PVF-10 source frame across splits;
official PVF-10 test set unchanged; PVF-10 train/val only from the official train folder; removed
frame crops absent; ISM class-conflict near-duplicates excluded; identical-pixel
pairs inside one split, pixel-identical with two native classes; both classes in
every split; and binary labels equal to `configs/labels.json`.

`tests/test_combined.py` additionally checks that combined frames equal the
concatenated frozen splits, that no crop is shared between combined splits, that
loading training or validation data opens no test record, that binary and coarse
indices agree across datasets, that `native_idx` is not pooled, the sampler counts,
reproducibility and evaluation guard, and the `PV_RAW_DIR` image location.

## 11. Limitations

- **PVF-10 dates and plants.** Frame grouping prevents crop-level and frame-level
  leakage, but every test date also appears in training. The authors report eight
  plants; no plant or panel identifier is published, so plant-level independence
  is not guaranteed.
- **ISM panel identity.** ISM has no site, flight or panel key. Exact and
  near-duplicates are grouped, but different images of the same physical module can
  remain in different splits.
- **Conservative duplicate screen.** Only exact pixel copies and pHash ≤ 1 pairs
  confirmed on native pixels are grouped; transformed relatives (rotated, cropped,
  rescaled) can be missed.
- **Label taxonomies differ.** The coarse groups are approximate (Section 8 of
  DOMAIN_SHIFT.md); PVF-10 `junction box heat` has no ISM counterpart.
- **No temperature information.** Pixel values are rendered colours or gray levels;
  neither dataset provides a mapping to physical temperature, and the PVF-10 colour
  map and its range per image are unknown.
- **Removed training data.** Removing frame-shared crops leaves 2,541 + 306 of the
  5,025 official PVF-10 training crops, which changes the class balance relative to
  the official release.
- **Combined source is ISM-dominated.** ISM provides 86.3 % of the combined training
  split and 86.7 % of the combined validation split, and the anomaly share differs
  (50 % ISM, 67–73 % PVF-10). A pooled validation score mostly reflects ISM; report
  per-dataset scores next to pooled ones. Balanced sampling repeats each PVF-10
  training crop 3–4 times per epoch, which increases the risk of overfitting PVF-10.
