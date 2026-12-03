# 3D CNN architecture sweep (2026-12-02/03)

From-scratch 3D CNN (`pipeline/models3d.py`, trained with `pipeline/train3d.py`) on raw frames, six
architecture configs, one run each. Raw logs, per-clip predictions and checkpoints are in `work/results/`
and `work/models/` (not in git); `python compare.py c3d` rebuilds the table below from them.

**Not compared to the team baseline yet.** "default" here is the default config of the 3D CNN, not the
ResNet-18 + TCN baseline in `models.py` / `train.py`, which has not been run on this machine. Both use the
same heads, losses, splits and val score, so the numbers are directly comparable once the baseline exists.

## Setup (identical for all runs)

- Data: `--data both` = 2645 train clips (434 real + 2211 synthetic); val = 73 real clips, held out by source
  video (no clip or source video shared with train; checked in `build_index.py` and asserted in `train3d.py`).
  Test set not touched.
- Input: 4 fps frames, resized to 112x200 (except config 3), 48-frame (12 s) training windows, whole clips at eval,
  horizontal flip augmentation.
- 20 epochs, AdamW lr 1e-3 wd 0.05, OneCycle, batch 8, fp16 mixed precision, seed 0.
- Model selection: best epoch on val by score = mean(type macro-F1, time within 1 s, box mIoU).
- Hardware: RTX 2060 6 GB, 12-core CPU. Each run took 27-37 min; training is bound by JPEG decoding
  (~0.2 s/batch), not the GPU. Total sweep 3 h 14 min (21:57-01:11).

## Configs

Temporal receptive field = frames each output frame sees (each temporal conv with kernel k adds k-1).

| Run | Flags | Params | Temporal RF | Final map | Blocks |
|---|---|---|---|---|---|
| default | *(none)*: channels 32,64,128,256, blocks 1,1,1,1, kt 3 | 4.2M | 19 fr = 4.75 s | 4x7 | 4 |
| 1 deeper | `--blocks 2,2,2,2` | 8.9M | 35 fr = 8.75 s | 4x7 | 8 |
| 2 temporal | `--kt 5 --stem_kt 5` | 6.6M | 37 fr = 9.25 s | 4x7 | 4 |
| 3 hires | `--size 144,256` | 4.2M | 19 fr = 4.75 s | 5x8 | 4 |
| 4 3stage | `--channels 32,64,128 --blocks 2,2,2` | 2.7M | 27 fr = 6.75 s | 7x13 | 6 |
| 5 wide | `--channels 64,128,256,512` | 15.1M | 19 fr = 4.75 s | 4x7 | 4 |

## Results (val, n = 73)

| Run | Best ep | **Score** | Score @ last ep | Type F1 | Acc | Time <1 s | Time MAE (s) | Time median (s) | Box mIoU | Box mIoU @ true time |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 3stage | 15 | **0.343** | 0.304 | **0.471** | 0.603 | **0.452** | 3.13 | 1.63 | 0.105 | 0.161 |
| 1 deeper | 17 | 0.318 | **0.305** | 0.440 | 0.589 | 0.397 | 3.14 | **1.58** | **0.118** | 0.176 |
| 3 hires | 11 | 0.315 | 0.260 | 0.427 | 0.575 | 0.425 | 3.82 | 1.67 | 0.093 | **0.180** |
| 2 temporal | 13 | 0.297 | 0.288 | 0.397 | 0.616 | 0.411 | **2.54** | 1.70 | 0.084 | 0.129 |
| 5 wide | 17 | 0.289 | 0.271 | 0.423 | **0.644** | 0.356 | 4.01 | 1.85 | 0.088 | 0.118 |
| default | 17 | 0.282 | 0.276 | 0.433 | 0.603 | 0.329 | 4.00 | 1.78 | 0.084 | 0.103 |

Score difference vs default, bootstrap over the 73 val clips (2000 resamples, 95% CI):

| Run | Δ score | 95% CI | P(Δ > 0) |
|---|---|---|---|
| 4 3stage | +0.059 | [-0.003, +0.123] | 0.97 |
| 1 deeper | +0.034 | [-0.019, +0.091] | 0.88 |
| 3 hires | +0.033 | [-0.018, +0.081] | 0.91 |
| 2 temporal | +0.017 | [-0.045, +0.072] | 0.72 |

## Analysis

- **Time accuracy follows the temporal receptive field.** The default and wide (4.75 s RF) have the worst
  time scores and identical time MAE (4.00 vs 4.01 s); every config with a larger RF does better. Wider temporal
  kernels (config 2, 9.25 s RF) cut gross errors most (clips off by >5 s: 21 -> 13; MAE 4.0 -> 2.5 s) but did not
  improve within-1 s precision more than the others: a wide kernel finds the right region of the clip but
  averages neighbouring frames, which blurs the exact frame.
- **Box accuracy is capped by spatial resolution and by time errors.** With the true crash frame, box mIoU
  follows how much spatial detail survives: 4x7 map 0.10-0.12, finer maps / more blocks 0.16-0.18. With the
  predicted frame, every model drops to 0.08-0.12, because the box is read at the predicted frame and the typical
  time error (~1.6 s) puts it on the wrong frame. Improving time prediction is likely the biggest lever on the
  box score as well.
- **Capacity alone does not help.** Wide (3.6x the default's parameters, same RF and map) scored +0.007, within
  noise, and had the highest accuracy but not a higher F1 (the extra capacity went to the common classes).
- **Higher resolution overfits.** Lowest train type loss (0.27), best epoch 11, then fell to 0.260 by epoch 20,
  below the default: more pixels with only 434 real clips.
- **The 3-stage net wins while being the smallest.** It improves both bottlenecks at once (RF 6.75 s, finest
  7x13 map) with the fewest parameters (2.7M), which suits the small real training set.

### Predicted vs actual (reasoning from the architecture)

| Prediction | Predictable? | Actual |
|---|---|---|
| Default is worst (smallest RF, coarsest map) | yes | yes (wide is close) |
| Larger temporal kernels reduce gross time errors | yes | yes |
| ...and improve within-1 s precision | mixed | only somewhat |
| Higher resolution overfits on small real data | plausibly | yes |
| Width alone adds little | yes | yes |
| Box mIoU low for every model | yes (box read at predicted frame) | yes, ~0.1 |
| 3-stage ranks first | not really | yes, but barely significant |
| Order of deeper / hires / temporal | no | within noise |

## Caveats

- One seed per config; 73 val clips (only 4 head-on), so macro-F1 is noisy and one clip moves accuracy by 1.4 pts.
- Only 3stage vs default approaches significance; the other variants overlap with each other and the default.
- Best epoch is selected on the same val set, so best-epoch scores are optimistic. At the last epoch, deeper
  (0.305) and 3stage (0.304) tie. Safer claim: deeper and 3stage beat the default; hires overfits.
- "Each config changes one thing" is not quite true: adding blocks also enlarges the temporal RF, and dropping a
  stage also adds depth; see the Configs table.

## Next steps

- Run the team baseline (`extract_features.py`, then `train.py --model tcn`) for the frozen pretrained 2D CNN
  vs from-scratch 3D CNN comparison.
- Combine the winners: `--channels 32,64,128 --blocks 2,2,2 --kt 5`.
- 2 more seeds for the top configs to get error bars.
