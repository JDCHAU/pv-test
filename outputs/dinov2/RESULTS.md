# DINOv2 on thermal module crops

Fine-tuning helped most when we trained on ISM and tested on PVF-10. Compared with a frozen linear probe, cross-entropy (CE) fine-tuning improved macro-F1 by 23.57 points in that direction and 2.74 points in the reverse direction. Supervised contrastive learning (SupCon) had the highest mean score on the pooled test set. When we tested on a dataset excluded from training, SupCon showed no consistent advantage over CE.

## Macro-F1 by training and test dataset

The table shows macro-F1 × 100, averaged over seeds 42, 43 and 44. The ± values are sample standard deviations across seeds.

For each of the 27 training runs, we selected one checkpoint on the training source's validation split. Testing each checkpoint on multiple datasets gave 63 scores in total. A and B share a checkpoint, as do C and D. For combined training, we used one checkpoint for E and F and pooled their predictions to compute G. ISM accounts for 2,002 of the 2,556 crops in G.

| Cell | Train → test | Linear probe | CE fine-tuning | SupCon |
|---|---|---:|---:|---:|
| A | ISM → ISM | 85.44 ± 0.25 | 92.11 ± 0.46 | 93.62 ± 0.55 |
| B | ISM → PVF-10 | 54.67 ± 1.64 | 78.24 ± 4.20 | 74.47 ± 3.85 |
| C | PVF-10 → PVF-10 | 88.44 ± 1.03 | 95.58 ± 0.28 | 94.49 ± 0.17 |
| D | PVF-10 → ISM | 70.70 ± 0.82 | 73.45 ± 2.54 | 73.40 ± 1.77 |
| E | Combined → ISM | 84.96 ± 0.42 | 92.67 ± 0.21 | 93.54 ± 0.27 |
| F | Combined → PVF-10 | 83.79 ± 1.43 | 95.19 ± 0.56 | 95.03 ± 0.59 |
| G | Combined → pooled | 85.45 ± 0.59 | 93.38 ± 0.08 | 94.04 ± 0.30 |

![Macro-F1 by method and dataset pair. Error bars show one sample standard deviation across seeds.](core/macro_f1.png)

## Transfer between datasets

For each seed we subtracted the score on the other dataset from the score on the training domain. A method can improve transfer and still have a larger gap if it improves even more on its own domain.

| Gap in macro-F1 points | Linear probe | CE fine-tuning | SupCon |
|---|---:|---:|---:|
| A − B, trained on ISM | 30.76 ± 1.52 | 13.87 ± 4.66 | 19.15 ± 3.69 |
| C − D, trained on PVF-10 | 17.74 ± 1.37 | 22.13 ± 2.57 | 21.10 ± 1.69 |

### Training on ISM

The linear probe scored 85.44 on ISM but only 54.67 on PVF-10. On PVF-10 it correctly classified 95.45% of anomalies and just 16.34% of healthy crops. Since 403 of the 554 test crops were anomalous, the probe still reached 73.89% accuracy. Balanced accuracy was only 55.89%.

Fine-tuning raised healthy recall to 73.73% while anomaly recall fell to 85.69%. The transfer gap narrowed from 30.76 to 13.87 points.

### Training on PVF-10

Fine-tuning improved macro-F1 by 7.14 points on PVF-10 and by 2.74 points on ISM. That explains why the reverse transfer gap widened even though the model performed better on ISM. Across all seven comparisons, CE outscored the probe at every seed.

### How SupCon compared with CE

Within each training domain, SupCon gained 1.51 points on ISM and lost 1.08 points on PVF-10 relative to CE. On the transfer tests, the result depended on the seed. For ISM → PVF-10, the differences were +4.12, −7.31 and −8.10 points for seeds 42, 43 and 44. For PVF-10 → ISM, the mean difference was just −0.05 points, with both gains and losses across seeds.

SupCon also uses two views per crop and a separate classifier stage. These experiments therefore compare two training procedures. They cannot isolate the effect of the loss function alone.

## Training on both datasets

How much combined training helped depends on the baseline. Compared with a CE model trained only on the other dataset, the combined model gained 19.22 points on ISM and 16.95 points on PVF-10. Compared with a CE model trained on the target dataset alone, the differences were +0.56 and −0.39 points, respectively. The combined linear probe scored 4.65 points lower on PVF-10 than the PVF-10 probe.

SupCon scored 0.66 points above CE on the pooled test set. It gained 0.87 points on ISM (E) and lost 0.16 points on PVF-10 (F). Both domains were present during training, so this comparison tells us little about transfer to a third dataset.

## PVF-10 thermal encoding

For the three PVF-10 fine-tuning runs, we changed only the image encoding. One version used the original thermal palette and the other used replicated grayscale. The ISM crops are grayscale in both cases. We computed the paired differences before rounding.

| Cell | Replicated gray | False-colour RGB | RGB − gray, paired |
|---|---:|---:|---:|
| C | 95.58 ± 0.28 | 94.77 ± 1.33 | −0.81 ± 1.32 |
| D | 73.45 ± 2.54 | 71.43 ± 7.90 | −2.02 ± 5.57 |

The original palette gave no consistent improvement in macro-F1. On ISM (D), the RGB scores differed from grayscale by −0.27, +2.48 and −8.25 points across the three seeds. Mean AUROC rose from 0.8181 to 0.8546, so RGB ranked anomalies better on average. With the same argmax decision rule, however, healthy recall fell from 86.71% to 70.10% while anomaly recall rose from 61.11% to 75.12%.

## Combined sampling

We used [validation scores](../../docs/DINO_PROTOCOL.md#sampling-decision-before-test-evaluation) to decide whether to test balanced sampling. PVF-10 trailed ISM at only one seed. Our rule required a deficit at all three, so we kept proportional sampling in every combined run. The effect of balancing the datasets remains an open question.

## Resource use

Each method ran nine times on Goethe-NHR with one AMD Instinct MI210 per job. Training time includes validation. For throughput we divided the total crop count by the time spent in the training loop. Peak memory is the maximum total memory allocated to GPU tensors during training.

| Core method | Total trainer time | Training views | Crops/s | Peak GiB |
|---|---:|---:|---:|---:|
| Probe | 0.445 h | 1,112,280 | 783 | 0.39 |
| CE | 0.942 h | 1,112,280 | 347 | 3.04 |
| SupCon | 1.995 h | 3,336,840 | 205 representation, 731 classifier | 5.71 representation, 0.39 classifier |

SupCon took 2.12 times as long as CE. Its first ten epochs used two views of each crop. The next ten trained a linear classifier on one view per crop with the encoder frozen.

[Slurm](allocations.csv) recorded 13,100 seconds for training and 872 seconds for evaluation across the main runs. The RGB comparison added 371 and 74 seconds, respectively. The total of 4.005 GPU-hours includes startup and counts the pilot once. It excludes setup and smoke tests. Several jobs ran in parallel.

## Limits and reproducibility

Earlier exploratory work used these same test sets, so they cannot serve as an independent holdout. The [validation pilot](../../docs/DINO_PROTOCOL.md#validation-pilot-and-protocol-freeze) determined the training budget before DINOv2 testing. Five of the 27 classifiers first reached their best validation score at epoch ten. We therefore cannot assume that all runs had converged.

The three seeds capture variation on fixed splits. They tell us little about new sites or imaging conditions. ISM contains 24 × 40 grayscale JPEGs, while PVF-10 contains rendered TIFFs of varying sizes, often with black corners. Differences in geometry, resampling, anomaly prevalence and anomaly types could all affect transfer. The [domain-shift analysis](../../docs/DOMAIN_SHIFT.md) documents these differences. A comparison of pretraining methods still requires the matched supervised ViT results.

### Checkpoint verification

Training and inference used commit `ce653fb`. We reloaded all 30 classifiers in the training environment and checked the selected epoch, crop counts and stage lengths. All 174 backbone tensors matched the pretrained weights in each of the nine linear probes. All 174 changed in each CE and SupCon run.

When we repeated the positional embedding interpolation with a different PyTorch version, one probe showed a maximum absolute difference of about 3.73 × 10⁻⁸. Exact tensor comparisons should use the software versions recorded below.

| Evidence | Core | Thermal RGB |
|---|---|---|
| Accuracy, balanced accuracy, macro-F1, AUROC, class recalls and gaps | [Means and SDs](core/summary.csv) · [Seeds](core/seed_metrics.csv) | [Means and SDs](encoding/summary.csv) · [Seeds](encoding/seed_metrics.csv) |
| Class decisions and probabilities | [Predictions](core/predictions.csv.gz) · [Confusion counts](core/confusion.csv) | [Predictions](encoding/predictions.csv.gz) · [Confusion counts](encoding/confusion.csv) |
| Selected checkpoints and learning curves | [Runs](core/runs.csv) · [Epochs](core/epochs.csv) | [Runs](encoding/runs.csv) · [Epochs](encoding/epochs.csv) |
| Software versions and file hashes | [Run metadata](core/report.json) · [Prediction files](core/prediction_index.csv) | [Run metadata](encoding/report.json) · [Prediction files](encoding/prediction_index.csv) |

The CSVs store scores as fractions. When counting samples, use either G or the individual rows from E and F to avoid double counting. The [reproduction guide](../../docs/DINOV2.md#checking-the-predictions) shows how to verify the scores directly from the predictions.
