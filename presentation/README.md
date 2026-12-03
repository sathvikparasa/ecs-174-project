# Presentation figures

Run from the repository root after installing `requirements.txt`:

```bash
python presentation/create_figures.py
```

This creates four PNGs in `presentation/figures/`. The checked-in `results_summary.json` is a compact snapshot of the grouped validation run (75 real clips, GRU seed 42, checkpoint selected by validation loss). It records both the source result-file paths and training-derived simple baseline values. It can recreate the figures without the dataset or ignored model outputs.

The labeled-time localization bar is an oracle diagnostic, not an end-to-end result. These are validation metrics; they are not directly comparable to results using another split. Original result files and the dataset are not included in this directory.
