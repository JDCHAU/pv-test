# Cross-dataset generalization for photovoltaic anomaly classification

Goethe University Frankfurt · Deep Learning for Computer Vision · WS 2026/27

The pipeline audits the original ISM and PVF-10 releases, trains an ImageNet ResNet-34 on one source, and measures transfer using the same checkpoint. Healthy is class 0. Class 1 includes physical damage, electrical or thermal findings, and temporary obstructions. Native labels and categories stay in the manifests.

- [Presentation summary](PRESENTATION_SUMMARY.md)
- [Dataset audit](outputs/statistics/DATASET_AUDIT.md), [frame-level evidence](outputs/statistics/pvf_frame_evidence.csv), and [exclusions](outputs/statistics/exclusions.csv)
- [Experimental results](outputs/results/RESULTS.md), [per-class metrics and runtimes](outputs/results/results.csv), and [figures](outputs/figures)
- [Experimental configuration](configs/experiments.json), [label mapping](configs/labels.json), [PVF folder aliases](configs/pvf_aliases.json), and [locked protocol](outputs/protocol.lock.json)

## Dataset foundation

`src/datasets` provides model-independent access to the frozen ISM and PVF-10 splits: verified split loading, binary/native/coarse labels, configurable preprocessing (resolution, false colour or grayscale, normalization, augmentation) and a PyTorch `PVDataset`. Training sources are `"ism"`, `"pvf"` and `"combined"`; a combined split joins the ISM and PVF-10 rows of the same frozen split (train 18,538, validation 2,305, test 2,556) and keeps each crop's `dataset` and `sample_id`.

```bash
python -m scripts.verify_splits      # fingerprints and leakage checks
python -m pytest -q tests/test_datasets.py tests/test_combined.py
```

```python
from src.datasets import AugmentConfig, PVDataset, make_loader, preset

cfg = preset("gray3")
train = PVDataset("combined", "train", cfg, augment=AugmentConfig())
loader = make_loader(train, batch_size=128, train=True, seed=0)   # sample-proportional (default)
balanced = make_loader(train, batch_size=128, train=True, seed=0, sampling="balanced")
test = PVDataset("combined", "test", cfg)                         # score by test.rows.dataset or pooled
```

Original images are read from `data/raw`, or from `$PV_RAW_DIR` when set (for example on a cluster).

- [Dataset documentation](docs/DATASET.md): acquisition, frozen splits and leakage corrections, labels, preprocessing options, usage, combined source and sampling, limitations
- [Domain-shift analysis](docs/DOMAIN_SHIFT.md): resolution, colour encoding, class distributions and anomaly categories

## DINOv2 experiments

The [DINOv2 experiments](outputs/dinov2/RESULTS.md) compare a linear probe, full fine-tuning and supervised contrastive learning. Each model trains on ISM, PVF-10 or both. The results include all three seeds for each setting and a separate comparison of grayscale and false-colour thermal images.

Download the per-crop predictions for the [main comparison](outputs/dinov2/core/predictions.csv.gz) or the [RGB experiment](outputs/dinov2/encoding/predictions.csv.gz).

[Comparison protocol](docs/DINO_PROTOCOL.md) · [Local setup, methods and evaluation](docs/DINOV2.md) · [Goethe-NHR setup and SLURM scripts](docs/GOETHE_DINOV2.md)

## Install on Windows

Use PowerShell in the repository root and 64-bit Python 3.12. This run used Python 3.12.10. The local environment and downloaded data stay outside Git.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install -r requirements.txt
$env:MPLCONFIGDIR = Join-Path (Get-Location) ".cache/matplotlib"
```

For a CPU installation, use `https://download.pytorch.org/whl/cpu` for the first pip command. Backend selection is automatic. The machine and exact installed versions are recorded in [environment.txt](outputs/environment.txt) and the protocol lock. On Linux, use `.venv/bin/python` for the same Python module commands.

## Download and verify

```powershell
& $py scripts/fetch.py
& $py -m scripts.audit
```

The download stage uses pinned releases, validates SHA-256 and ZIP CRCs, and extracts into `data/raw/`. If a download requires manual access, place the official file at the corresponding path and rerun the download stage.

| Dataset | Official file | Local destination |
|---|---|---|
| ISM | [Repository ZIP](https://github.com/RaptorMaps/InfraredSolarModules/blob/master/2020-02-14_InfraredSolarModules.zip) | `data/raw/ism/2020-02-14_InfraredSolarModules.zip` |
| PVF-10 | [Authors’ Drive download](https://drive.google.com/file/d/1SQq0hETXi8I3Kdq9tDAEVyZgIsRCbOah/view?usp=sharing) | `data/raw/pvf/PVF-10.zip` |

The audit decodes and hashes originals, reconciles class names, screens for duplicates and checks frame-level evidence. It produces a standalone report before training. All stages consume the original PVF TIFFs. `data/processed/manifest.csv` records each original label, binary mapping, official folder, assigned split, related-image group and reason for any exclusion. Separate source train/validation and evaluation manifests allow the training entry point to operate without reading test records.

## Train and evaluate

```powershell
& $py -m scripts.experiment smoke
& $py -m pytest -q
& $py -m scripts.experiment lock
& $py -m scripts.experiment train ism
& $py -m scripts.experiment evaluate A B
& $py -m scripts.report
& $py -m scripts.experiment train pvf
& $py -m scripts.experiment evaluate C D
& $py -m scripts.report
```

The smoke test uses real source training and validation images. It verifies two-logit outputs, head-only updates, frozen BatchNorm buffers and exact predictions after checkpoint reload. The first model construction downloads official ImageNet weights into the project cache if necessary. The full SHA-256 is checked before training.

| Run | Train and select on | Test on | Checkpoint |
|---|---|---|---|
| A | ISM | ISM | `checkpoints/ism.pth` |
| B | ISM | PVF-10 | Same as A |
| C | PVF-10 | PVF-10 | `checkpoints/pvf.pth` |
| D | PVF-10 | ISM | Same as C |

The locked baseline uses seed 42, 128 × 128 inputs, batch size 32, three epochs, unweighted cross-entropy, and AdamW. Padding is zero after ImageNet normalization. Training caches original and mirrored frozen features in memory, samples the training flip independently each epoch, and fits the head at learning rate 0.001. Validation uses the original orientation. Source validation macro-F1 selects the checkpoint, with the earliest epoch winning a tie. The majority predictor uses the source training labels. Each evaluation checks the checkpoint and manifest fingerprints. A protocol mismatch stops the run. Use a fresh project copy for a new protocol to preserve the existing results.

## Separate partial fine-tuning run

```powershell
& $py -m scripts.experiment train ism_ft
& $py -m scripts.experiment evaluate FT_A FT_B
& $py -m scripts.report
```

After all evaluations, independently recompute the summary metrics and confirm checkpoint replay, split disjointness, and allowed parameter changes.

```powershell
& $py -m scripts.verify
```

This run starts from the selected ISM checkpoint, updates the final residual stage and head, and keeps BatchNorm buffers fixed. Its learning rates are 0.00001 and 0.0001, respectively. Its outputs have separate filenames.

## Reading the results

Accuracy, balanced accuracy, macro-F1, precision, recall, AUROC and per-class performance are computed from saved sample-level predictions. Precision and recall in the summary use anomaly as the positive class. AUROC uses the continuous anomaly probability and is undefined for a single-class target. Confusion matrices put reference classes on rows and predictions on columns. Generalization gaps are within-source minus cross-dataset scores, in percentage points. Training and evaluation times are measured in seconds. Derivative PNGs, unverified plant assignments and physical-temperature estimates are outside the model inputs.

ISM carries the Raptor Maps MIT notice. PVF-10 permits noncommercial photovoltaic fault research with citation of Wang et al. (2024). Its license covers the dataset. [ISM repository](https://github.com/RaptorMaps/InfraredSolarModules) · [PVF-10 license](https://github.com/wangbobby1026/PVF-Dataset/blob/master/LICENSE.md) · [PVF-10 paper](https://doi.org/10.1016/j.apenergy.2024.124187)
