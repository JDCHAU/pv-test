# Cross-dataset generalization for photovoltaic anomaly classification

## Verified datasets

| dataset   |   records |   decoded |   unmapped |   classes |   extra_byte_copies |   extra_pixel_copies |   eligible |
|:----------|----------:|----------:|-----------:|----------:|--------------------:|---------------------:|-----------:|
| ism       |     20000 |     20000 |          0 |        12 |                  22 |                   22 |      19998 |
| pvf       |      5579 |      5579 |          0 |        10 |                   7 |                    7 |       3401 |

| dataset   |   Healthy |   Anomaly |
|:----------|----------:|----------:|
| ism       |     10000 |     10000 |
| pvf       |      1519 |      4060 |

ISM metadata contains 20,000 records. Five published class counts differ from the archive. PVF has three resolutions of the same crop identifiers. We used its original TIFFs and reconciled class names across official folders. All 20,000 ISM JPEGs are 24 pixels wide by 40 high and grayscale. All 5,579 PVF originals are 8-bit-per-channel color TIFFs, spanning 1,734 dimensions (20–170 px wide, 26–212 px high).

Of 396 frame identifiers occurring in both PVF folders, 396 were corroborated. The corrected PVF split keeps all 554 official test crops and removes 2,178 related crops from the original training pool. See the [standalone audit](outputs/statistics/DATASET_AUDIT.md) for control comparisons, pixel evidence, exclusions and the official-to-corrected split comparison.

| dataset   | split    |   healthy |   anomaly |
|:----------|:---------|----------:|----------:|
| ism       | excluded |         1 |         1 |
| ism       | test     |      1001 |      1001 |
| ism       | train    |      7995 |      8002 |
| ism       | val      |      1003 |       996 |
| pvf       | excluded |       485 |      1693 |
| pvf       | test     |       151 |       403 |
| pvf       | train    |       783 |      1758 |
| pvf       | val      |       100 |       206 |

## Preliminary results

| run   | source   | target   |    n |   accuracy |   balanced_accuracy |   macro_f1 |   auroc |
|:------|:---------|:---------|-----:|-----------:|--------------------:|-----------:|--------:|
| A     | ism      | ism      | 2002 |      0.836 |               0.836 |      0.836 |   0.907 |
| B     | ism      | pvf      |  554 |      0.722 |               0.550 |      0.541 |   0.635 |
| C     | pvf      | pvf      |  554 |      0.821 |               0.767 |      0.771 |   0.883 |
| D     | pvf      | ism      | 2002 |      0.605 |               0.605 |      0.562 |   0.690 |
| FT_A  | ism_ft   | ism      | 2002 |      0.883 |               0.883 |      0.883 |   0.957 |
| FT_B  | ism_ft   | pvf      |  554 |      0.733 |               0.562 |      0.555 |   0.687 |

A–D are baselines with a frozen backbone and a trained classification head. FT_A and FT_B use the separately specified final-stage fine-tuning. Full precision, recall, class support, majority comparisons, and runtimes are in the [results table](outputs/results/results.csv).

## Generalization gaps in percentage points

| pair            |   accuracy |   balanced_accuracy |   macro_f1 |   precision |   recall |   auroc |
|:----------------|-----------:|--------------------:|-----------:|------------:|---------:|--------:|
| A minus B       |      11.41 |               28.61 |      29.52 |       10.81 |   -12.18 |   27.18 |
| C minus D       |      21.59 |               16.20 |      20.96 |        8.48 |    59.61 |   19.25 |
| FT_A minus FT_B |      14.98 |               32.09 |      32.71 |       10.96 |    -2.99 |   27.03 |

## Interpretation

- ISM training gave macro-F1 0.836 on its own test set and 0.541 on PVF. On the external set, healthy recall was 0.172 and anomaly recall was 0.928.
- PVF training gave macro-F1 0.771 on its own test set and 0.562 on ISM. On the external set, healthy recall was 0.921 and anomaly recall was 0.290.
- On PVF, the ISM baseline recognized 26 of 151 healthy panels and 374 of 403 anomalies. Its 72.2% accuracy compares with 72.7% for always predicting the source majority (anomaly). Balanced accuracy and macro-F1 expose this imbalance.
- Final-stage ISM fine-tuning gave within-dataset macro-F1 0.883 and cross-dataset macro-F1 0.555. The transfer change versus the frozen baseline was +1.45 percentage points for this seed.

A transfer gap combines acquisition, image rendering, anomaly taxonomy, and class-prevalence differences. These experiments cannot isolate their individual effects. The positive class includes both damage and external conditions. Source training majorities and fixed argmax decisions were selected independently of target test outcomes.

## Limitations and next steps

- One seed and one held-out cohort per dataset. Source-frame grouping leaves physical-panel and plant independence unverified. The authors report eight PVF plants.
- ISM supplies low-resolution thermal intensity; PVF provides rendered color. There is no demonstrated common temperature calibration. A conservative duplicate screen can miss changes in viewpoint or palette.
- Next, establish an independent site mapping and repeat on grouped seeds. Use source-only validation to design a prespecified color or anomaly-family ablation.

## Suggested presentation figures

1. Show the real class montages side by side to explain the input and label shifts.
2. Show the [official train/test crop pair](outputs/figures/pvf_frame_overlap.png) alongside the corrected PVF counts.
3. Show [transfer comparison](outputs/figures/transfer_comparison.png), then the [A confusion matrix](outputs/figures/A_confusion.png) and [B confusion matrix](outputs/figures/B_confusion.png) for class-specific behavior.

## Run status

- A — completed
- B — completed
- C — completed
- D — completed
- FT_A — completed
- FT_B — completed

Dataset sources: [Raptor Maps ISM](https://github.com/RaptorMaps/InfraredSolarModules) and [Wang et al., PVF-10](https://doi.org/10.1016/j.apenergy.2024.124187).
