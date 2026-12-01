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
- **Splits**: real clips use `split_in_distribution` (507 train / 1520 test); 15% of real-train is held out as `val` (77 clips). All 2211 synthetic (CARLA) clips are `train`. Test is real-only.
- **Variable frame rate**: many real clips are VFR, so `accident_frame / fps` does not equal `accident_time`. Frames are sampled at 4 fps using decoded timestamps (`CAP_PROP_POS_MSEC`), which match the labels exactly; `meta.npz` stores each kept frame's timestamp (`times`), original frame index (`frame_idx`) and every frame's timestamp (`all_ts`).
- **Keyframes**: the full-res (≤1280 px wide) frame at the labelled accident frame, for YOLO.
- **Class imbalance across domains**: synthetic is mostly rear-end/head-on, real test is mostly single/t-bone.
- Synthetic clips also have per-frame object boxes and collision boxes in `ACCIDENT/synthetic_videos/annotations/` (not used yet).
