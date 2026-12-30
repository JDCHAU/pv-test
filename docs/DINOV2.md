# DINOv2 for photovoltaic anomaly classification

These experiments classify thermal images of individual modules as healthy (0) or anomalous (1). We train on ISM, PVF-10 or both datasets, using the same frozen splits as the rest of the project. The [DINOv2 results](../outputs/dinov2/RESULTS.md) are separate from the earlier ResNet pilot.

To reproduce the published runs, use the [binary configuration](../configs/dinov2/binary.json) and [run list](../configs/dinov2/draft-runs.csv). Training and evaluation used commit `ce653fb`. The reporting commands below use the current branch. The tests still use `draft.json`.

The DINOv2 code handles model loading, training, Slurm jobs and reporting. It uses Imer's dataset loaders and the project's binary metrics. The [prediction files](#checking-the-predictions) let Xinran compare models on the same crops. The [comparison protocol](DINO_PROTOCOL.md) lists the settings for Zhou's supervised ViT.

## Local setup and tests

Run these commands from the repository root in PowerShell with 64-bit Python 3.12. The example installs PyTorch for CPU. For a compatible NVIDIA GPU, use the wheel index `https://download.pytorch.org/whl/cu126`.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements-dinov2.txt
& $py -m pip check
& $py -m scripts.verify_splits
& $py -m pytest -q -ra tests/test_dinov2.py tests/test_supcon.py
& $py -m pytest -q -ra tests/test_datasets.py tests/test_protocol.py
```

Most DINOv2 tests use the frozen split files, synthetic images and small networks. One test builds ViT-S/14 and checks how the loader adapts the pretrained weights from 518 to 224 pixels. The tests for image transforms, frame grouping and near-duplicates also need the original images.

### Datasets and pretrained weights

Run `python scripts/fetch.py` to download both datasets, or follow the [manual setup instructions](DATASET.md). Keep the existing split files. To check the images and run the full suite, use `python -m scripts.verify_splits --images` followed by `python -m pytest -q -ra`.

The model loads its weights from the file named by `PV_WEIGHTS`. The following commands download the pinned checkpoint, check its SHA-256 hash and test that it loads correctly.

```powershell
$revision = "bdc84086a163e3e7e6745d534c5f44c97dd493ef"
$expected = "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"
$cache = New-Item -ItemType Directory -Force .cache/dinov2
$download = Join-Path $cache.FullName "model.safetensors.part"
$env:PV_WEIGHTS = Join-Path $cache.FullName "model.safetensors"
curl.exe --fail --location --retry 2 --output $download "https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/$revision/model.safetensors"
if ($LASTEXITCODE -ne 0) { throw "Weight download failed" }
if ((Get-FileHash -LiteralPath $download).Hash.ToLowerInvariant() -ne $expected) { throw "Weight fingerprint mismatch" }
Move-Item -LiteralPath $download -Destination $env:PV_WEIGHTS -Force
& $py -m pytest -q tests/test_dinov2.py -k pretrained_integration
```

### Quick check on real images

The smoke test takes two crops per class from each dataset, giving eight training crops and eight validation crops in the combined binary task. It runs one FP32 epoch per stage and reloads the selected checkpoint to check the validation predictions. It never reads test images.

```powershell
$trial = Get-Date -Format "yyyyMMdd-HHmmss"
foreach ($method in "probe","finetune","supcon") {
    & $py -m scripts.dinov2 smoke --source combined --method $method --seed 42 --weights $env:PV_WEIGHTS --run-dir ".cache/dinov2/smoke/$trial-$method"
    if ($LASTEXITCODE -ne 0) { throw "Smoke failed for $method" }
}
```

## Training methods

| Method | What gets trained | Epochs |
|---|---|---|
| `probe` | A linear classifier on the 384-dimensional CLS embedding. The pretrained encoder stays frozen in evaluation mode. | 10 |
| `finetune` | The pretrained encoder and a new linear classifier, each with its own learning rate. | 10 |
| `supcon` | First the encoder and projection MLP. Then a new linear classifier with the learned encoder frozen. | 10 per stage |

For all three methods, we keep the first classifier checkpoint that reaches the highest macro-F1 on the training source's validation split.

ViT-S/14 divides the image into 14 × 14 patches. The [pretrained model](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m) (Apache-2.0) uses a 37 × 37 patch grid at 518 pixels. Our 224-pixel inputs give a 16 × 16 grid. The loader checks the file hash, resizes the spatial position embeddings with bicubic interpolation and leaves the CLS position unchanged. It then loads the backbone with strict checks on tensor names and shapes.

### How SupCon forms positive pairs

Each crop produces two independently augmented views. For an anchor view, every other view with the same class label is a positive, including the second view of that crop. We L2-normalize the projected embeddings, so their dot product gives cosine similarity.

For anchor `i`, [SupCon](https://arxiv.org/abs/2004.11362) averages `−log(exp(sim(i,p)/T) / Σ exp(sim(i,a)/T))` over positives `p`. The sum covers every other view `a` in the batch. With 32 crops, each anchor has 63 other views to compare against.

The loss uses FP32 log-sum-exp for numerical stability. A batch can contain a single class. If only one crop remains at the end of an epoch, the representation stage skips it.

## Data splits and evaluation

Set `PV_RAW_DIR` to the parent of the extracted `ism/` and `pvf/` directories. The adapter uses `read_source`, `PVDataset` and `make_loader` to read the splits and decode images on demand. The reader checks each CSV against the split lock. Run `python -m scripts.verify_splits` for checks across files.

Training reads only the training and validation splits of the chosen source. With proportional sampling, each combined epoch visits every eligible crop once. ISM accounts for 86.3% of the training crops.

| Training source | Train | Validation | Test sets scored with the same checkpoint |
|---|---:|---:|---|
| ISM | 15,997 | 1,999 | A on ISM, B on PVF-10 |
| PVF-10 | 2,541 | 306 | C on PVF-10, D on ISM |
| Combined | 18,538 | 2,305 | E on ISM, F on PVF-10, G on all 2,556 crops |

B and D measure transfer between datasets. E and F show how one model performs on the two domains it trained on. We concatenate the predictions from E and F before computing G. Earlier exploratory work used these same test sets, so an independent evaluation would require a new holdout.

The predicted class is the one with the largest logit. An exact tie goes to the first class. Binary AUROC uses the anomaly probability, `prob_1`.

### Image preprocessing and labels

The default `gray3` transform repeats the grayscale image across three channels. It preserves orientation and aspect ratio, resizes the longest side to 224 pixels with bicubic interpolation, then centers the image on black padding. ImageNet normalization comes last. Only training uses random horizontal flips (probability 0.5).

For the thermal encoding comparison, use `--source pvf --method finetune --colour rgb` and keep the other settings fixed. RGB here refers to the false colours in the thermal image.

For the optional five-class task, copy the configuration, set `label` to `coarse` and pass the new file with `--config`. The loader skips masked records. Use the shared coarse labels when combining datasets because the native class indices have different meanings. The report includes macro-F1 over the five classes, per-class recall and one-vs-rest AUROC. If a class has no positive or no negative examples, its AUROC and the overall macro-AUROC are undefined.

The three methods, three training sources and three seeds give 27 runs and 63 test evaluations. SupCon adds a second stage to nine runs, bringing the total to 36 training stages. The [PVF-10 pilot](DINO_PROTOCOL.md#validation-pilot-and-protocol-freeze) explains the ten-epoch budget.

## Training and evaluating a model

This example fine-tunes on ISM with seeds 42, 43 and 44. Set `$source` to `ism`, `pvf` or `combined` and `$method` to `probe`, `finetune` or `supcon`. One SupCon command runs both stages.

```powershell
$source = "ism"
$method = "finetune"
$colour = "gray3"
$config = "configs/dinov2/binary.json"
$root = ".cache/dinov2/runs"
$digest = (Get-FileHash $config).Hash.ToLowerInvariant()
$dirs = foreach ($seed in 42,43,44) { "$root/$digest/$source-$method-$seed-$colour" }
foreach ($seed in 42,43,44) {
    & $py -m scripts.dinov2 train --config $config --source $source --method $method --colour $colour --seed $seed --weights $env:PV_WEIGHTS --run-dir $dirs[$seed-42]
    if ($LASTEXITCODE -ne 0) { throw "Training failed for seed $seed" }
}
```

Before using the test sets, check the selected checkpoint with `python -m scripts.dino_validation RUN_DIR NEW_REPORT_DIR`. This exports the validation curve and scores by dataset. Once the settings and checkpoint choices are final, run evaluation separately for each seed.

```powershell
foreach ($dir in $dirs) {
    & $py -m scripts.dinov2 evaluate --run-dir $dir
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $dir" }
}
& $py -m scripts.dinov2 summarize @dirs
```

### Files in a run directory

| File | Contents |
|---|---|
| `config.json` | Settings used for this run, including any command-line overrides |
| `history.json` | Training loss, validation scores and timings by epoch |
| `best.pt`, `validation.csv` | Selected classifier and its validation predictions |
| `run.json` | Class order, file hashes, Git revision, software versions, device and training time |
| `evaluation/metrics.json` | Scores for each test set and the checkpoint hash |
| `evaluation/*_predictions.csv` | One row per crop for each evaluation cell |

The prediction files include sample ID, dataset, split, native label, category, group, frame, true and predicted classes and a probability for each class in the order listed in `run.json`. Each row also identifies the model revision, method, training source, seed, encoding, sampling scheme, label set and the hashes of the checkpoint and configuration.

The summary reports accuracy, balanced accuracy, macro-F1, AUROC and per-class recall. Confusion matrices use true classes as rows and predicted classes as columns. For five classes, the summary also gives one-vs-rest AUROCs and the number of seeds with a defined value for each metric.

We compute the transfer gaps (A − B and C − D) separately for each seed, then report their mean and sample standard deviation (divisor `n−1`). Multiply the CSV values by 100 to express gaps in percentage points.

The seed controls Python, NumPy, PyTorch and the data loaders. Even with deterministic kernels, results can vary across hardware and library versions. Back up the entire run directory for replay. If training stops partway through, keep the files for diagnosis and retry in a new directory.

## Generating the reports

After evaluating every row in the run list, use the [Goethe environment variables](GOETHE_DINOV2.md) and choose an unused destination for each report. The reporting script checks the checkpoint hashes, test IDs and labels, recomputes the scores, and verifies that G contains exactly the rows from E and F. It also checks that runs share the same training environment and the same evaluation environment.

```bash
python -m scripts.dino_report --manifest configs/dinov2/draft-runs.csv --config "$PV_CONFIG" \
    --output-root "$PV_OUTPUT" --destination "$PV_WORK/reports/core"
python -m scripts.dino_report --manifest configs/dinov2/pvf-encoding.csv --config "$PV_CONFIG" \
    --output-root "$PV_OUTPUT" --destination "$PV_WORK/reports/encoding"
```

## Checking the predictions

`runs.csv` lists the selected epochs, validation scores, run times and checkpoint hashes. `epochs.csv` gives the learning curves and training costs. The report also includes per-seed scores, summary statistics, confusion matrices and a macro-F1 plot.

The following example checks the compressed predictions against `report.json` and recomputes macro-F1 without downloading the images or weights. For the RGB experiment, replace `core` with `encoding`. The hashes of the original per-cell CSVs are in `prediction_index.csv`.

```python
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

folder = Path("outputs/dinov2/core")
path = folder / "predictions.csv.gz"
report = json.loads((folder / "report.json").read_bytes())
assert hashlib.sha256(path.read_bytes()).hexdigest() == report["predictions_sha256"]
rows = pd.read_csv(path, keep_default_na=False, dtype={"frame": str, "prob_1": "float32"})
identity = ["method", "training_source", "colour", "sampling", "seed", "cell", "sample_id"]
assert not rows.duplicated(identity).any()
scores = pd.read_csv(folder / "seed_metrics.csv")
scores = scores[scores.metric.str.endswith("/macro_f1")].set_index(["method", "seed", "metric"])
groups = rows.groupby(["method", "seed", "cell"])
assert len(groups) == report["cells"]
for (method, seed, cell), table in groups:
    value = f1_score(table.y_true, table.y_pred, average="macro")
    key = (method, seed, cell + "/macro_f1")
    assert abs(value - scores.at[key, "value"]) < 1e-12
```

To compare methods, match rows by training source, seed, cell and sample ID, keeping the encoding and sampler fixed. Counting G alongside E and F would count each crop twice.

## Predicting one crop

Call `load_predictor(run_dir)` once, then pass an image path to the returned function. It applies the saved transform and returns a probability for each class. The run directory needs `best.pt`, `config.json` and `run.json`. Keep the model files outside Git.

```python
from pathlib import Path

import torch
from src.datasets import PreprocessConfig, to_float
from src.datasets.preprocess import load_image
from src.training.dino import reload_run

def load_predictor(run_dir):
    device = torch.device("cpu")
    model, cfg, record = reload_run(Path(run_dir), device)
    prep = PreprocessConfig.from_dict(cfg["preprocess"])

    @torch.inference_mode()
    def predict_crop(path):
        image = torch.tensor(load_image(path, prep), device=device).unsqueeze(0)
        probabilities = model(to_float(image, prep)).softmax(dim=1)[0].tolist()
        return dict(zip(record["classes"], probabilities))

    return predict_crop
```
