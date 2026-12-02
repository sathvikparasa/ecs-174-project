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
| 2026-12-01 | Puja | Codex (OpenAI), GPT-6.1 Terra Light | Reviewed repository and proposal, explained setup and feature extraction, and outlined next project steps | `AI_USAGE.md`; project guidance | |
| 2026-12-01 | Puja | Codex (OpenAI), GPT-6.1 Terra Light | Inspected five real training clips, their accident times and bounding boxes; generated a frame comparison | clip comparison image; analysis | |
| 2026-12-01 | Puja | Codex (OpenAI), GPT-6.1 Terra Light | Implemented a frozen-feature full-clip bidirectional GRU for crash time and type, and ran a small training and validation smoke test | `pipeline/train_gru.py`, `README.md`, smoke-test outputs in `work/` | |
| 2026-12-01 | Puja | Codex (OpenAI), GPT-6.1 Terra Light | Compared GRU validation predictions with training-derived majority-class and median-time baselines; inspected per-class performance | validation analysis in chat | |
| 2026-12-01 | Puja | Codex (OpenAI), GPT-6.1 Terra Light | Analyzed real and synthetic class distributions, added optional real-clip classification weighting, and ran and compared a 10-epoch validation experiment | `pipeline/train_gru.py`; `work/models/gru_real_weight_best.pt`; `work/results/gru_real_weight_*` | |
| 2026-12-01 | Puja | Codex (OpenAI), GPT-6.1 Terra Light | Added predicted-time-weighted type pooling, smoke-tested and trained a 10-epoch comparison, and analyzed validation metrics | `pipeline/train_gru.py`; `work/models/gru_time_pool_best.pt`; `work/results/gru_time_pool_*` | |
| 2026-12-01 | Puja | Codex (OpenAI), GPT-6.1 Terra Light | Examined original model validation errors by type and duration; generated predicted-versus-labeled frame comparisons | validation error analysis and image | |
| 2026-12-01 | Puja | Codex (OpenAI), GPT-6.1 Terra Light | Implemented spatial-grid feature projection, smoke-tested and trained a 10-epoch GRU comparison, and analyzed validation errors | `pipeline/train_gru.py`; `work/models/gru_grid_best.pt`; `work/results/gru_grid_*` | |
| 2026-12-01 | Puja | Codex (OpenAI), GPT-6.1 Terra Light | Ran and compared three additional random-seed training runs of the original GRU on the validation split | `work/models/gru_seed{11,22,33}_best.pt`; `work/results/gru_seed*` | |
| 2026-12-02 | Puja | Codex (OpenAI), GPT-6.1 Terra Light | Audited current split for duplicate paths and potential cross-split source-video groups using filename heuristics; compared validation subsets | split audit and validation analysis in chat | |
| 2026-12-02 | Puja | Codex (OpenAI), GPT-6.1 Terra Light | Implemented and verified a deterministic source-grouped real train/validation split, preserving official test assignments and excluding potential train-test source overlap; generated a shareable manifest | `pipeline/build_index.py`, `README.md`, `splits/grouped_in_distribution.csv`, `work/index.csv` | |
| 2026-12-02 | Puja | Codex (OpenAI), GPT-6.1 Terra Light | Retrained the original GRU for 10 epochs on the source-grouped split and evaluated the best validation-loss checkpoint | `work/models/gru_grouped_seed42_best.pt`; `work/results/gru_grouped_seed42_*` | |
| 2026-12-02 | Puja | Codex (OpenAI), GPT-6.1 Terra Light | Implemented and ran fixed-box and YOLO localization baselines on grouped validation clips at predicted and labeled times | `pipeline/localization_baseline.py`, `README.md`, `work/results/localization_grouped_*` | |
| 2026-12-02 | Puja | Codex (OpenAI), GPT-6.1 Terra Light | Implemented and evaluated nearby-vehicle union-box localization and oracle candidate diagnostics on grouped validation | `pipeline/localization_pairs.py`, `README.md`, `work/results/localization_pairs_grouped_*` | |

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
| 2026-12-01 | Puja | Chose a frozen pretrained ResNet-18 with a single-layer bidirectional GRU for full-clip time and type prediction; defer YOLO localization. |
| 2026-12-02 | Puja | Adopted source-grouped real train/validation assignments, retained official real test assignments, and excluded apparent train-test source overlaps from training. |

## External code, models and data

| Item | Version | Use |
|---|---|---|
| ACCIDENT dataset (Picek et al., CVPR 2026 Workshops) | as downloaded (`accident.zip`) | all data and labels |
| PyTorch / torchvision | 2.2.2 / 0.17.2 (Intel Mac); newer CUDA builds on GPU machines, record exact version | training, data loading |
| torchvision ResNet-18 ImageNet weights (`IMAGENET1K_V1`) | torchvision 0.17.2 | frozen per-frame feature extractor |
| Ultralytics YOLOv8 (COCO-pretrained `yolov8n.pt` / `yolov8s.pt`) | ultralytics 8.3.253 | vehicle detection for the accident box |
| OpenCV | 4.11.0 | video decoding, frame resizing |
| NumPy / pandas / scikit-learn | 1.26.4 / 3.0.6 / 1.9.1 | data handling, splits, metrics |
