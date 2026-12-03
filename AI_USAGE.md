# AI tool and external code log

Running log for report §5.1 ("External Code and AI Tool Use"). **Everyone appends an entry whenever an AI tool
writes code, debugs, interprets results, or drafts/edits text**, including what a human checked afterwards.

Entry format: date · person · tool + model · task · files/outputs affected · what a human verified

## AI tools

| Date | Person | Tool / model | Task | Files / outputs | Human verification |
|---|---|---|---|---|---|
| 2026-11-30 | Nguyen | Claude Code (Anthropic), model Claude Opus 5.5 (`claude-opus-5-5`) | Explored the ACCIDENT dataset (metadata, label format, frame rates); found that real clips are variable-frame-rate and that labels match decoded timestamps, not `frame/fps` | analysis only | |
| 2026-11-30 | Nguyen | same | Wrote the data pipeline: unified index + train/val/test split, 4 fps timestamp-based frame extraction, keyframe export, frame-level PyTorch dataset, evaluation metrics | `pipeline/build_index.py`, `extract_frames.py`, `dataset.py`, `metrics.py`, `config.py` | |
| 2026-11-30 | Nguyen | same | Wrote (optional, partially run) frozen ResNet-18 feature extraction and a YOLO box-selection script; drafted then deleted a CNN model/training script at Nguyen's request | `pipeline/extract_features.py`, `pipeline/yolo_boxes.py` | |
| 2026-11-30 | Nguyen | same | Computed trivial baselines (majority class, median time, mean box) and a source-video leakage check across splits | numbers in planning notes | |
| 2026-11-30 | Nguyen | same | Planned experiments, compute budget and report outline against the course template | planning notes | |
| 2026-11-30 | Nguyen | same | Set up repo (`.gitignore`, `requirements.txt`, `README.md`, this log) | repo files | |
| 2026-12-02 | Nguyen | Claude Code (Anthropic), model Claude Opus 5.5 (`claude-opus-5-5`) | Downloaded/unzipped the ACCIDENT dataset, set up `.venv` (Python 3.12 via uv, torch 2.15 + CUDA 13.2 on RTX 2060), ran `build_index.py` and `extract_frames.py`; checked train/val/test splits for clip and source-video overlap (train/val: none; train/test: 3 source videos from the official split) | `ACCIDENT/`, `.venv/`, `work/index.csv`, `work/frames/` (not in git) | |
| 2026-12-02 | Nguyen | same | Wrote a from-scratch 3D CNN (residual 3D conv stages, time never strided, same type/time/box heads as `models.Net`) with the architecture set from the command line, its training script, and a script to compare runs | `pipeline/models3d.py`, `pipeline/train3d.py`, `pipeline/compare.py` | |
| 2026-12-03 | Nguyen | same | Benchmarked training time, ran the 6-config 3D CNN sweep (configs proposed by the AI, chosen by Nguyen), analysed the results (receptive field / spatial map / bootstrap CIs) and wrote them up | `experiments/3dcnn_sweep.md`; `work/results/c3d_*` (not in git) | |

## Human decisions

Decisions made by team members (not by the AI tool), including where they overrode or redirected AI work.

| Date | Person | Decision |
|---|---|---|
| 2026-11-30 | Nguyen | Set the task: classify accident type, predict accident time, and localize the accident with a box, using a CNN on video frames plus a pretrained YOLO detector for boxes, on the ACCIDENT dataset. |
| 2026-11-30 | Nguyen | Follow the original proposal only roughly, not as a fixed plan. |
| 2026-11-30 | Nguyen | Stopped the AI from building the CNN: the team designs and builds the models itself. Had the AI stop the partially run ResNet-18 feature extraction and delete its CNN model, training and inference scripts. |
| 2026-11-30 | Nguyen | Scoped the AI's work to the data pipeline only ("just worry about the data for now"). |
| 2026-11-30 | Nguyen | Repo holds code only; each teammate downloads the ACCIDENT dataset separately. |
| 2026-11-30 | Nguyen | Compute: two Colab Pro accounts, Nguyen's RTX 2060 (6 GB) desktop, possibly a third member's GPU; deadline in 3 days. |
| 2026-11-30 | Nguyen | Use AI agents to speed up work, and disclose all AI use in the report's §5.1 via this log. |
| 2026-12-02 | Nguyen | Took over the CNN. Starting fresh with a 3D CNN on raw frames; Nguyen chooses the architectures to try. The baseline (`train.py`) evaluation is left to its author. |

## External code, models and data

| Item | Version | Use |
|---|---|---|
| ACCIDENT dataset (Picek et al., CVPR 2026 Workshops) | as downloaded (`accident.zip`) | all data and labels |
| PyTorch / torchvision | 2.2.2 / 0.17.2 (Intel Mac); newer CUDA builds on GPU machines, record exact version | training, data loading |
| torchvision ResNet-18 ImageNet weights (`IMAGENET1K_V1`) | torchvision 0.17.2 | frozen per-frame feature extractor |
| Ultralytics YOLOv8 (COCO-pretrained `yolov8n.pt` / `yolov8s.pt`) | ultralytics 8.3.253 | vehicle detection for the accident box |
| OpenCV | 4.11.0 | video decoding, frame resizing |
| NumPy / pandas / scikit-learn | 1.26.4 / 3.0.6 / 1.9.1 | data handling, splits, metrics |
