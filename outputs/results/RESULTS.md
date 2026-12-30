# Experiment results

| run   | model    |    n |   accuracy |   balanced_accuracy |   macro_f1 |   precision |   recall |   auroc |
|:------|:---------|-----:|-----------:|--------------------:|-----------:|------------:|---------:|--------:|
| A     | model    | 2002 |      0.836 |               0.836 |      0.836 |       0.858 |    0.806 |   0.907 |
| A     | majority | 2002 |      0.500 |               0.500 |      0.333 |       0.500 |    1.000 |   0.500 |
| B     | model    |  554 |      0.722 |               0.550 |      0.541 |       0.749 |    0.928 |   0.635 |
| B     | majority |  554 |      0.727 |               0.500 |      0.421 |       0.727 |    1.000 |   0.500 |
| C     | model    |  554 |      0.821 |               0.767 |      0.771 |       0.871 |    0.886 |   0.883 |
| C     | majority |  554 |      0.727 |               0.500 |      0.421 |       0.727 |    1.000 |   0.500 |
| D     | model    | 2002 |      0.605 |               0.605 |      0.562 |       0.786 |    0.290 |   0.690 |
| D     | majority | 2002 |      0.500 |               0.500 |      0.333 |       0.500 |    1.000 |   0.500 |
| FT_A  | model    | 2002 |      0.883 |               0.883 |      0.883 |       0.864 |    0.908 |   0.957 |
| FT_A  | majority | 2002 |      0.500 |               0.500 |      0.333 |       0.500 |    1.000 |   0.500 |
| FT_B  | model    |  554 |      0.733 |               0.562 |      0.555 |       0.754 |    0.938 |   0.687 |
| FT_B  | majority |  554 |      0.727 |               0.500 |      0.421 |       0.727 |    1.000 |   0.500 |

## Within minus cross, percentage points

| pair            |   accuracy |   balanced_accuracy |   macro_f1 |   precision |   recall |   auroc |
|:----------------|-----------:|--------------------:|-----------:|------------:|---------:|--------:|
| A minus B       |      11.41 |               28.61 |      29.52 |       10.81 |   -12.18 |   27.18 |
| C minus D       |      21.59 |               16.20 |      20.96 |        8.48 |    59.61 |   19.25 |
| FT_A minus FT_B |      14.98 |               32.09 |      32.71 |       10.96 |    -2.99 |   27.03 |

Per-class precision, recall, F1, support, confusion counts, runtime and checkpoint fingerprints are in results.csv. Times are wall-clock seconds. Frozen training includes both feature extraction and head optimization.
