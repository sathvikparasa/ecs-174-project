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
| 3. Sanity check | `python sanity_check.py` | `work/results/sanity_check.jpg`: crash frame and GT box for 4 real and 4 synthetic clips | seconds |
| 4. ResNet-18 features | `python extract_features.py [--flip]` | `work/features/<clip>.npy` | ~2 h on CPU; uses CUDA/MPS automatically (`--device` to override) |
| 5. Train | `python train.py --model {mlp,tcn,gru,transformer}` | `work/models/<name>.pt`, `work/results/<name>_{log.json,val_pred.csv}` | ~10 min per model on an M-series GPU |
| 5b. Ablations | `--data {real,synthetic,both}`, `--pool {grid,global}`, `--flip` | same | |
| 5c. CV (for the box selector) | `python train.py --model M --folds 5 --fold k --name NAME` for k = 0..4 | `work/results/NAME_f<k>_oof.csv` | |
| 5d. Test predictions (once) | `python train.py --name NAME_s0 --model M --eval_only --test` | `work/results/NAME_s0_test_pred.csv` | |
| 5e. 3D CNN (from scratch, on frames; skips step 4) | `python train3d.py [--channels 32,64,128,256 --blocks 1,1,1,1 --kt 3 --size 112,200]` | same files, name `c3d_...`; `python compare.py` tables all runs | |
| 6. YOLO boxes | `python yolo_boxes.py detect --set train`, `detect --set eval --pred NAME_s0`, `fit --oof NAME`, `eval --pred NAME_s0` | `work/results/NAME_s0_box_report.json`, `NAME_s0_{val,test}_final.csv` | ~10 min |
| 7. Final report | `python evaluate.py --name NAME_s0 --split test [--boxes NAME_s0_test_final.csv]` | `*_report.json`, time-curve / confusion / failure-case figures | ~1 min |

Load clips with `dataset.ClipFrames` (JPEG frames) or `dataset.ClipFeatures` (precomputed features, memory-mapped); `collate` pads both and returns a mask. Models are in `models.py`: one shared set of type / time / box heads on top of a per-frame MLP, temporal CNN, GRU or transformer.

## Data notes

- **Labels**: `type` (5 classes: single, t-bone, rear-end, sideswipe, head-on), `accident_time` (s), `accident_frame`, and the accident box `x1,y1,x2,y2` normalized to [0,1]. The box is the union of the colliding vehicles at the moment of contact and is often small.
- **Splits**: real clips use `split_in_distribution` (507 train / 1520 test). About 15% of real-train is held out as `val` (73 clips), **grouped by source video** (the `group` column): several clips can come from one video (`real__X_0_00`, `real__X_5_00`), and a clip-level split leaked the same scene into train and val. CV folds in `train.py` are grouped the same way. All 2211 synthetic (CARLA) clips are `train`. Test is real-only.
- **Variable frame rate**: many real clips are VFR, so `accident_frame / fps` does not equal `accident_time`. Frames are sampled at 4 fps using decoded timestamps (`CAP_PROP_POS_MSEC`), which match the labels exactly; `meta.npz` stores each kept frame's timestamp (`times`), original frame index (`frame_idx`) and every frame's timestamp (`all_ts`).
- **Keyframes**: the full-res (≤1280 px wide) frame at the labelled accident frame, for YOLO.
- **Class imbalance across domains**: synthetic is mostly rear-end/head-on, real test is mostly single/t-bone.
- Synthetic clips also have per-frame object boxes and collision boxes in `ACCIDENT/synthetic_videos/annotations/` (not used yet).
