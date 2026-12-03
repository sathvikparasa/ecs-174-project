# Puja's experiment results

These files preserve local validation outputs from the `puja-gru-localization` branch. They are not test results. Each JSON contains the saved metrics and, for GRU runs, the configuration and checkpoint epoch. Prediction CSVs contain per-clip predictions; model checkpoints, video data, and extracted features are not included.

## Source-grouped split (75 validation clips)

The current shared manifest is `splits/grouped_in_distribution.csv` (427 real plus 2,211 synthetic training clips; 75 real validation; 1,520 real test; 5 excluded real clips). Grouping relies on a filename heuristic. `gru_grouped_seed42` uses seed 42, 10 training epochs and the lowest-validation-loss checkpoint at epoch 5.

| Method | Accuracy | Macro F1 | Time MAE (s) |
|---|---:|---:|---:|
| Majority class / median time baseline | 0.160 | 0.055 | 3.138 |
| ResNet-18 + bidirectional GRU | 0.520 | 0.329 | 2.631 |

The baseline selects the majority class and median time from the full training split, including synthetic clips. Localization's fixed-box baseline instead averages **real** training boxes.

| Localization method | Time used | Mean IoU | IoU ≥ 0.3 |
|---|---|---:|---:|
| Fixed real-training mean box | Not applicable | 0.044 | 2/75 |
| Highest-confidence YOLO single vehicle | GRU prediction | 0.037 | 4/75 |
| Nearby YOLO vehicle pair | GRU prediction | 0.077 | 9/75 |
| Nearby YOLO vehicle pair | Labeled time (oracle diagnostic) | 0.224 | 20/75 |

The candidate-oracle metrics in `localization_pairs_grouped_metrics.json` choose the candidate using ground truth and are diagnostic upper bounds, not usable system predictions.

## Earlier ungrouped split (77 validation clips)

These experiments used a different train/validation assignment and cannot be compared directly to the grouped-split results. The best checkpoint in each run was selected by minimum validation loss. Results are a single run per row except the additional seed runs shown below.

| Experiment | Seed | Selected epoch | Accuracy | Macro F1 | Time MAE (s) |
|---|---:|---:|---:|---:|---:|
| Original GRU | 42 | 10 | 0.558 | 0.365 | 2.110 |
| Original GRU, one epoch | 42 | 1 | 0.506 | 0.378 | 2.738 |
| Original GRU | 11 | 2 | 0.442 | 0.317 | 2.753 |
| Original GRU | 22 | 10 | 0.519 | 0.297 | 2.631 |
| Original GRU | 33 | 5 | 0.558 | 0.301 | 2.483 |
| Triple real-clip type loss weight | 42 | 6 | 0.481 | 0.324 | 2.512 |
| Predicted-time-weighted pooling | 42 | 6 | 0.519 | 0.282 | 2.340 |
| Spatial grid projection | 42 | 2 | 0.481 | 0.277 | 2.752 |

The mean across the original model's four seeds was 0.519 accuracy, 0.320 macro F1 and 2.494 seconds time MAE. Four-clip smoke tests and the small timing benchmark are excluded from this report because they are not substantive model evaluations.
