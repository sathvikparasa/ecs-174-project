# ACCIDENT data pipeline

Turns the ACCIDENT video clips into frames + labels for accident type, accident time and accident location (box).

## Setup

1. Get the dataset (`accident.zip`, ~16 GB, not in git) and unzip it in the repo root so you have `ACCIDENT/metadata-real.csv`, `ACCIDENT/real_videos/`, `ACCIDENT/synthetic_videos/`, ...
2. `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`

## Run (from `pipeline/`)

| Step | Command | Output | Time (i5 Mac) |
|---|---|---|---|
| 1. Index + splits | `python build_index.py` | `work/index.csv` | seconds |
| 2. Frames | `python extract_frames.py --workers 6` | `work/frames/<clip>/*.jpg`, `meta.npz`; `work/keyframes/<clip>.jpg` | ~35 min, 6 GB |
| (optional) ResNet-18 features | `python extract_features.py` | `work/features/<clip>.npy` | ~2 h |

Then load clips with `dataset.ClipFrames` (see its docstring).

## Data notes

- **Labels**: `type` (5 classes: single, t-bone, rear-end, sideswipe, head-on), `accident_time` (s), `accident_frame`, and the accident box `x1,y1,x2,y2` normalized to [0,1]. The box is the union of the colliding vehicles at the moment of contact and is often small.
- **Splits**: the official `split_in_distribution` real test set stays intact (1,520 clips). Of the official real training clips, 427 are training, 75 are validation, and 5 are excluded because their inferred source also appears in test. The real train/validation split groups inferred source videos; all 2,211 synthetic clips are training only. `splits/grouped_in_distribution.csv` records exact assignments, including excluded clips. Source grouping is a filename heuristic; verify shared source IDs when possible.
- **Variable frame rate**: many real clips are VFR, so `accident_frame / fps` does not equal `accident_time`. Frames are sampled at 4 fps using decoded timestamps (`CAP_PROP_POS_MSEC`), which match the labels exactly; `meta.npz` stores each kept frame's timestamp (`times`), original frame index (`frame_idx`) and every frame's timestamp (`all_ts`).
- **Keyframes**: the full-res (≤1280 px wide) frame at the labelled accident frame, for YOLO.
- **Class imbalance across domains**: synthetic is mostly rear-end/head-on, real test is mostly single/t-bone.
- Synthetic clips also have per-frame object boxes and collision boxes in `ACCIDENT/synthetic_videos/annotations/` (not used yet).

## Full-clip temporal baseline

After feature extraction, train the frozen ResNet-18 + bidirectional GRU baseline from `pipeline/`:

```bash
python train_gru.py --epochs 10 --batch-size 8 --name gru
```

For a quick setup check, run `python train_gru.py --epochs 1 --limit-train 8 --limit-val 4 --batch-size 4 --name smoke_gru`. The best checkpoint is selected by validation loss; predictions and metrics are saved under `work/results/` and the checkpoint under `work/models/`. Specify `--device mps` or `--device cuda` when supported; CPU is the default. For final test evaluation add `--evaluate-test` to a full training run, after making design decisions using validation.

This offline model uses the complete clip, including frames after the crash. It spatially averages the frozen features, masks padded frames, and predicts crash time and type; it does not predict a location or establish live detection and false-alarm performance. The existing YOLO selector expects additional outputs and is not yet connected to this baseline.

The grouped split supersedes the original ungrouped split. Models and validation results trained on the previous split must be retrained before comparison; previously extracted frames and features can be reused. An existing original index may be retained locally at `work/index_previous_ungrouped.csv`. The split manifest should be shared with teammates so everyone evaluates the same clips.

## Validation localization baselines

After training the grouped GRU, run `python localization_baseline.py` from `pipeline/`. This evaluates a mean real-training box and the highest-confidence YOLOv8s vehicle box at the GRU-predicted time. It also reports an oracle diagnostic using the labeled accident frame. Missing vehicle detections use the mean training box. Outputs are written to `work/results/localization_grouped_*`; the script verifies that the predictions match the current validation split. The detector may download pretrained weights on first use.

For the nearby-vehicle pair comparison, run `python localization_pairs.py` from `pipeline/`. It reports a confidence-based pair selection rule and diagnostic oracle candidate scores; the latter use validation ground truth and are not deployable predictions.
