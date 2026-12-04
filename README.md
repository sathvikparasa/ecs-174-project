# Detecting car crashes from traffic cameras (ECS 174)

Given a clip from a fixed traffic camera (ACCIDENT dataset), predict the crash type (5 classes), the crash time
and a box around the crash.

| Folder | What | Author |
|---|---|---|
| `approach1/` | Frozen pretrained frame features (ResNet-18, DINOv2) + temporal model (MLP / TCN / GRU / transformer), stitching, cross-validated ensemble, YOLO box selector. **Final model.** | Sathvik Parasa |
| `approach2/` | 3D CNN trained from scratch on raw frames; six-design sweep in `approach2/experiments/` | Hai Dang Nguyen |
| `report_draft.tex`, `figures/` | Report | team |
| `AI_USAGE.md` | AI tool use log | team |

The ResNet-18 + BiGRU baseline is on the `puja-gru-localization` branch.

Each approach folder is self-contained: it has its own copy of the shared data pipeline (`config.py`,
`build_index.py`, `extract_frames.py`, `dataset.py`, `metrics.py`), and run every command from inside the folder.
Both folders read the data from `ACCIDENT/` and write to `work/` in the repo root, so steps 1–2 only need to run
once.

## Setup

1. Get the dataset (`accident.zip`, ~16 GB, not in git) and unzip it in the repo root so you have
   `ACCIDENT/metadata-real.csv`, `ACCIDENT/real_videos/`, `ACCIDENT/synthetic_videos/`, ...
2. `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`

## Shared data steps (from either folder)

| Step | Command | Output | Time |
|---|---|---|---|
| 1. Index + splits | `python build_index.py` | `work/index.csv` | seconds |
| 2. Frames | `python extract_frames.py --workers 6` | `work/frames/<clip>/*.jpg`, `meta.npz`; `work/keyframes/<clip>.jpg` | ~35 min, 6 GB |
| 3. Sanity check | `python sanity_check.py` | `work/results/sanity_check.jpg` | seconds |

## Approach 1 (`cd approach1`)

| Step | Command | Output |
|---|---|---|
| 4. Features | `python extract_features.py` (ResNet-18), `python extract_features.py --backbone dinov2` | `work/features/`, `work/features_dinov2/` |
| 5. Rounds 1–2 | `python train.py --model {mlp,tcn,gru,transformer} [--data real\|synthetic\|both] [--pool grid\|global] [--seed S]` | `work/models/<name>.pt`, `work/results/<name>_{log.json,val_pred.csv}` |
| 6. Round 3 CV, k = 0..4 | `python train.py --model transformer --feats dinov2 --stitch 1.0 --folds 5 --fold k --name r3_dino_tf_stitch1 --test` and `python train.py --model gru --feats dinov2 --stitch 0.5 --folds 5 --fold k --name r3_dino_gru_stitch --test` | `work/results/<name>_f<k>_{oof,val_pred,test_pred}.csv` |
| 7. Compare configs | `python cv_report.py NAME ...`, `python long_val.py NAME ...` (validation padded to test length) | printed tables |
| 8. Final ensemble | `python final_ensemble.py --type r3_dino_tf_stitch1 --time r3_dino_tf_stitch1 r3_dino_gru_stitch --split {val,test} --save` | `work/results/final_{split}_pred.csv`, `final_{split}_timeprob.npz` |
| 9. YOLO box selector | `python yolo_boxes.py detect --set train`, `detect --set eval --pred final`, `fit --oof r3_dino_tf_stitch1`, `eval --pred final` | `work/results/final_{val,test}_final.csv`, `final_box_report.json` |
| 10. Test report | `python evaluate.py --name final --split test --boxes final_test_final.csv --ckpts r3_dino_tf_stitch1_f{0..4} r3_dino_gru_stitch_f{0..4}` | `work/results/final_test_yolo_report.json` and figures |
| 11. Figures, demo | `python figures.py`, `python demo_video.py` | `work/figures/*.png`, `work/figures/demo.mp4` |

Optional experiments that did not make the final model: `tracks.py` (YOLO + ByteTrack motion features) and
`type_fusion.py` (motion features fused with the type head).

## Approach 2 (`cd approach2`)

| Step | Command | Output |
|---|---|---|
| 4. Train a design | `python train3d.py [--channels 32,64,128,256 --blocks 1,1,1,1 --kt 3 --size 112,200]` | `work/models/c3d_*.pt`, `work/results/c3d_*` |
| 5. Compare runs | `python compare.py` | table of all `c3d_*` runs |

The six designs, their results and the analysis are in `approach2/experiments/3dcnn_sweep.md`.

## Data notes

- **Labels**: `type` (5 classes: single, t-bone, rear-end, sideswipe, head-on), `accident_time` (s), `accident_frame`, and the accident box `x1,y1,x2,y2` normalized to [0,1]. The box is the union of the colliding vehicles at the moment of contact and is often small.
- **Splits**: real clips use `split_in_distribution` (507 train / 1520 test). About 15% of real-train is held out as `val` (73 clips), **grouped by source video** (the `group` column): several clips can come from one video (`real__X_0_00`, `real__X_5_00`), and a clip-level split leaked the same scene into train and val. CV folds in `train.py` are grouped the same way. All 2211 synthetic (CARLA) clips are `train`. Test is real-only.
- **Variable frame rate**: many real clips are VFR, so `accident_frame / fps` does not equal `accident_time`. Frames are sampled at 4 fps using decoded timestamps (`CAP_PROP_POS_MSEC`), which match the labels exactly; `meta.npz` stores each kept frame's timestamp (`times`), original frame index (`frame_idx`) and every frame's timestamp (`all_ts`).
- **Keyframes**: the full-res (≤1280 px wide) frame at the labelled accident frame, for YOLO.
- **Class imbalance across domains**: synthetic is mostly rear-end/head-on, real test is mostly single/t-bone.
