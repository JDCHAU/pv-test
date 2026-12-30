# DINOv2 and supervised ViT comparison

## Matched training settings

The planned comparison pairs DINOv2 ViT-S/14 with Zhou's ImageNet-supervised DeiT-III-S/16. Use the same frozen ISM, PVF-10 and combined splits for both models, with binary labels (0 healthy, 1 anomaly) and seeds 42, 43 and 44.

DINOv2 uses the LVD-142M checkpoint and a 384-dimensional CLS embedding. The models differ in patch size, architecture, pretraining data and training procedure. These differences limit what we can attribute to the pretraining objective alone.

| Component | Matched setting |
|---|---|
| Input | 224 × 224, `gray3`, original orientation. Resize the longest side with bicubic interpolation, center on black padding and apply ImageNet normalization. |
| Augmentation | Flip each training view horizontally with probability 0.5. No augmentation during validation or testing. |
| Combined sampling | Use all 18,538 training crops once per epoch. Select the checkpoint on all 2,305 validation crops pooled together. |
| Optimization | FP32, batch size 32, AdamW, weight decay 0.01. Constant learning rates of 0.00001 for the encoder and 0.001 for the classifier and projector. |
| Duration | Ten epochs per stage. The probe trains only the classifier. Full fine-tuning updates the pretrained encoder and classifier together. |
| SupCon | Train the encoder and a 128-dimensional projector with two views per crop at temperature 0.1. Freeze the resulting encoder and train a new linear classifier. |
| Checkpoint | For each method, training source and seed, keep the first epoch with the highest source-validation macro-F1 during classifier training. The SupCon representation stage always runs for ten epochs. |
| Prediction | Choose the largest logit. An exact tie goes to class 0. |

The [configuration](../configs/dinov2/binary.json) and [27 runs](../configs/dinov2/draft-runs.csv) give the DINOv2 settings for each comparison. SupCon processes twice as many views per crop during representation learning and trains a classifier afterward. For a fair cost comparison, report crop and view counts, time and peak memory separately for each stage.

### Supervised ViT

For the DeiT-III runs, use the same splits, transformations, batch size, seed pairs, test sets and checkpoint rule. Start with the optimizer settings above. If the architecture needs different settings, document the reason and limit tuning to a comparable pilot on source validation. Include the exact checkpoint release, weight hash, pretraining dataset, normalization and any changes to the positional embeddings.

The DINOv2 runs on Goethe used Python 3.12.10, PyTorch 2.11.0+rocm7.2, torchvision 0.26.0+rocm7.2 and timm 1.0.15. [Software versions and split hashes](../outputs/dinov2/core/report.json)

## Validation pilot and protocol freeze

We fine-tuned on PVF-10 with seed 42, using all 2,541 training crops and 306 validation crops. Training loss fell from 0.4253 to 0.0594. Validation macro-F1 peaked at 0.9668 in epoch 3, dropped to 0.9237 in epoch 5 and recovered to 0.9629 by epoch 10.

None of the last seven epochs improved on epoch 3. We kept ten epochs per stage and selected the checkpoint with the best validation score. This pilot covered one dataset, method and seed. We also used the same small validation set to choose the duration and the checkpoint.

We reused the pilot as the seed 42 PVF-10 fine-tuning run after checking its configuration, source files and checkpoint against commit `ce653fb` and `run.json`. These checks took place before test evaluation. Job 1828492 took 228 seconds including startup, of which 203.4 seconds were spent in the trainer.

Selected checkpoint SHA-256 `1e83a1c0257b536f36e373cc525e0c58ec7e8500112750b309b402b089bbb754`

[Validation scores by epoch](../outputs/dinov2/validation/pvf-finetune-42/curve.csv) · [Learning curves](../outputs/dinov2/validation/pvf-finetune-42/validation.png)

## Ablation design

### Thermal encoding

Does the original PVF-10 palette help the classifier recognize anomalies, or does it encourage reliance on colours missing from ISM? We repeated PVF-10 fine-tuning with the [original false-colour images](../configs/dinov2/pvf-encoding.csv) and compared each run with its `gray3` counterpart at the same seed. Each run used one encoding throughout training, validation and testing. Converting ISM images to RGB simply repeats the grayscale channel. We report PVF-10 (C) and ISM (D) [separately](../outputs/dinov2/RESULTS.md#pvf-10-thermal-encoding).
### Combined sampling

ISM contributes 86.3% of the combined training crops. Before test evaluation, we set a condition for trying balanced sampling. PVF-10 validation macro-F1 had to be lower than ISM's at all three seeds, using the checkpoint selected on pooled validation for each seed. We recorded that rule in `91eade6`.

If the condition held and GPU time allowed, the comparison would change only `sampling` to `balanced`. Each epoch would draw 9,269 crops per dataset, keeping the total at 18,538. Both sampling schemes would use the same validation distribution, selection rule and test sets E, F and G.

### Sampling decision before test evaluation

Only seed 44 met the condition. We therefore kept proportional sampling for all combined runs. Each row below uses the same classifier for the pooled and per-dataset scores. The decision and [validation scores](../outputs/dinov2/validation/combined-finetune.csv) were recorded in `602836e` before testing.

| Seed | Selected epoch | Pooled | ISM | PVF-10 |
|---:|---:|---:|---:|---:|
| 42 | 9 | 0.9382 | 0.9360 | 0.9480 |
| 43 | 6 | 0.9323 | 0.9284 | 0.9513 |
| 44 | 9 | 0.9366 | 0.9369 | 0.9257 |

The thermal encoding experiment was independent of this decision. We ran all three RGB seeds.

## Evaluation across seeds

Use the [per-crop predictions](../outputs/dinov2/core/predictions.csv.gz) to compare methods on the same samples. The files include the class order, probabilities, predicted labels and hashes identifying the configuration and checkpoint. The [run table](../outputs/dinov2/core/runs.csv) and [learning curves](../outputs/dinov2/core/epochs.csv) give the corresponding validation results.

For each seed, subtract B from A and D from C to measure the drop in macro-F1 when testing on the other dataset. Report the mean and sample standard deviation over the three seeds. For G, concatenate E and F before scoring. Training already included both domains.

Earlier work examined the same test sets. B and D measure transfer on those samples. A fresh holdout would require a separate evaluation. [File formats and commands](DINOV2.md)
