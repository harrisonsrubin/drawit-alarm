# Evaluation summary (test split)

## Classification

| Slice | Model | Classes | Accuracy | Top-3 | Top-5 | Macro F1 | ROC-AUC | PR-AUC | Params | CPU ms |
|---|---|---|---|---|---|---|---|---|---|---|
| A-I | mobilenet | 157 | 0.806 | 0.939 | 0.965 | 0.805 | 0.997 | 0.875 | 1,678,781 | 79.3 |
| A-I | gru | 157 | 0.799 | 0.935 | 0.962 | 0.798 | 0.997 | 0.870 | 240,829 | 1.2 |
| A-I | blend | 157 | 0.851 | 0.957 | 0.976 | 0.850 | 0.998 | 0.912 | 1,919,610 | 79.1 |
| J-R | mobilenet | 90 | 0.837 | 0.954 | 0.975 | 0.837 | 0.997 | 0.905 | 1,610,106 | 79.7 |
| J-R | gru | 90 | 0.826 | 0.948 | 0.971 | 0.824 | 0.997 | 0.896 | 232,186 | 0.4 |
| J-R | blend | 90 | 0.878 | 0.967 | 0.983 | 0.877 | 0.998 | 0.935 | 1,842,292 | 79.8 |
| S-Z | mobilenet | 98 | 0.865 | 0.963 | 0.978 | 0.865 | 0.998 | 0.929 | 1,618,306 | 80.2 |
| S-Z | gru | 98 | 0.846 | 0.955 | 0.974 | 0.845 | 0.998 | 0.915 | 233,218 | 1.3 |
| S-Z | blend | 98 | 0.899 | 0.974 | 0.985 | 0.899 | 0.999 | 0.952 | 1,851,524 | 80.9 |

## Accuracy on partial drawings

| Slice | Model | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| A-I | mobilenet | 0.303 | 0.506 | 0.745 | 0.806 |
| A-I | gru | 0.461 | 0.609 | 0.757 | 0.797 |
| A-I | blend | 0.409 | 0.607 | 0.804 | 0.851 |
| J-R | mobilenet | 0.379 | 0.569 | 0.784 | 0.837 |
| J-R | gru | 0.540 | 0.672 | 0.797 | 0.826 |
| J-R | blend | 0.493 | 0.671 | 0.843 | 0.878 |
| S-Z | mobilenet | 0.373 | 0.580 | 0.813 | 0.865 |
| S-Z | gru | 0.554 | 0.693 | 0.817 | 0.846 |
| S-Z | blend | 0.508 | 0.696 | 0.864 | 0.899 |

## Dismissal simulation (target in top 3, checked after each stroke)

| Slice | Model | Drawings | Dismissed | Mean strokes | Mean % of drawing | By stroke 1 | By stroke 3 |
|---|---|---|---|---|---|---|---|
| A-I | mobilenet | 3140 | 0.964 | 2.634 | 0.616 | 0.304 | 0.744 |
| A-I | gru | 3140 | 0.957 | 2.434 | 0.581 | 0.356 | 0.776 |
| A-I | blend | 3140 | 0.976 | 2.482 | 0.588 | 0.343 | 0.785 |
| J-R | mobilenet | 1800 | 0.971 | 2.424 | 0.600 | 0.383 | 0.791 |
| J-R | gru | 1800 | 0.966 | 2.279 | 0.575 | 0.431 | 0.806 |
| J-R | blend | 1800 | 0.982 | 2.252 | 0.572 | 0.423 | 0.830 |
| S-Z | mobilenet | 1960 | 0.970 | 2.349 | 0.613 | 0.374 | 0.808 |
| S-Z | gru | 1960 | 0.967 | 2.127 | 0.577 | 0.451 | 0.837 |
| S-Z | blend | 1960 | 0.983 | 2.145 | 0.577 | 0.452 | 0.849 |

## Most confused pairs (MobileNet)

**A-I:** cake → birthday cake (245), cup → coffee cup (166), birthday cake → cake (166), hockey stick → golf club (123), guitar → cello (118), goatee → beard (114), hot tub → bathtub (93), golf club → hockey stick (88)

**J-R:** ocean → river (104), pool → pond (82), oven → microwave (81), marker → pencil (73), pencil → marker (71), piano → keyboard (66), pond → pool (50), passport → power outlet (49)

**S-Z:** school bus → van (116), suitcase → square (106), underwear → shorts (86), tiger → zebra (84), truck → van (81), sweater → t-shirt (73), trumpet → trombone (73), trombone → trumpet (73)

