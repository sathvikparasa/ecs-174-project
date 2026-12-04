"""Report / presentation figures for the final model, in one consistent style. Writes PNGs to work/figures/.

  python figures.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from config import INDEX, RESULTS, CLASSES, FRAMES, WORK
from metrics import summarize

OUT = WORK / "figures"
OUT.mkdir(exist_ok=True)

RED, GOLD, GREEN, BLUE = "#b5443b", "#e0a43a", "#3d8a52", "#3b73b0"
GRAY, INK, MUTED, GRID = "#a3a3a3", "#222222", "#555555", "#e6e6e6"
FINAL, ROUND2, BASE = RED, GOLD, GRAY
UP, DOWN = r"  $\uparrow$", r"  $\downarrow$"
NAMES = {"single": "Single", "t-bone": "T-bone", "rear-end": "Rear-end", "sideswipe": "Sideswipe", "head-on": "Head-on"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIX Two Text", "Times New Roman"], "mathtext.fontset": "stix",
    "font.size": 11, "axes.titlesize": 14, "axes.labelsize": 12, "text.color": INK, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#888888", "axes.linewidth": 0.8, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": INK, "ytick.left": False, "xtick.major.size": 4,
    "legend.frameon": False, "legend.fontsize": 11, "savefig.dpi": 220, "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

CONST_T = None  # median crash time of real train clips, set in load()


def load():
    global CONST_T
    df = pd.read_csv(INDEX)
    real = df[(df.split == "train") & (df.source == "real")]
    te = df[df.split == "test"].copy()
    te["dur"] = [np.load(FRAMES / c / "meta.npz")["times"][-1] for c in te.clip_id]
    CONST_T = real.accident_time.median()
    final = pd.read_csv(RESULTS / "final_test_final.csv")                   # YOLO boxes, final time/type
    r2 = pd.read_csv(RESULTS / "transformer_both_grid_s1_test_final.csv")
    base = te.copy()
    base["pred_label"] = real.label.mode()[0]
    base["pred_time"] = CONST_T
    base[["px1", "py1", "px2", "py2"]] = real[["x1", "y1", "x2", "y2"]].mean().values
    for d in (final, r2):
        d.drop(columns=[c for c in ("dur",) if c in d], inplace=True)
    final = final.merge(te[["clip_id", "dur"]], on="clip_id")
    r2 = r2.merge(te[["clip_id", "dur"]], on="clip_id")
    return df, te, final, r2, base


def finish(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def label_bars(ax, bars, fmt="{:.0%}", dy=0.012):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h), ha="center", va="bottom", fontsize=9.5, color=INK)


def legend_below(fig, handles, labels, ncol, y=-0.02):
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, handlelength=1.4,
               columnspacing=2.0)


# --------------------------------------------------------------------------- 1. headline results
def results_vs_baselines(final, r2, base):
    m = {k: summarize(d) for k, d in (("base", base), ("r2", r2), ("final", final))}
    panels = [("Crash type" + UP, [("Accuracy", "acc"), ("Macro-F1", "macro_f1")]),
              ("Crash time" + UP, [("Within 1 s", "time_within_1s"), ("Within 2 s", "time_within_2s")]),
              ("Box" + UP, [("mIoU", "box_miou")])]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[2, 2, 1.15], wspace=0.25))
    w = 0.26
    for ax, (title, mets) in zip(axs, panels):
        x = np.arange(len(mets))
        handles = []
        for i, (k, c) in enumerate((("base", BASE), ("r2", ROUND2), ("final", FINAL))):
            bars = ax.bar(x + (i - 1) * (w + 0.02), [m[k][key] for _, key in mets], w, color=c, zorder=2)
            label_bars(ax, bars, "{:.3f}" if title.startswith("Box") else "{:.0%}")
            handles.append(bars)
        ax.set_xticks(x, [n for n, _ in mets])
        ax.set_title(title, pad=10)
        top = max(m[k][key] for k in m for _, key in mets)
        ax.set_ylim(0, top * 1.2)
        if not title.startswith("Box"):
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.tick_params(axis="x", length=0)
    legend_below(fig, handles, ["Baseline", "Round 2", "Final"], 3, y=0.0)
    finish(fig, "1_results_vs_baselines")


# --------------------------------------------------------------------------- 2. timing error curve
def timing_cdf(final, r2, base):
    xs = np.linspace(0, 5, 251)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    series = [("Final", final, FINAL, "-"), ("Round 2", r2, ROUND2, "-"),
              ("Baseline", base, GRAY, (0, (4, 3)))]
    for name, d, c, ls in series:
        e = (d.pred_time - d.accident_time).abs().values
        y = [(e <= x).mean() for x in xs]
        ax.plot(xs, y, color=c, lw=2, ls=ls, zorder=3)
        for t in (1, 2):
            v = (e <= t).mean()
            ax.plot(t, v, "o", ms=7, color=c, mec="white", mew=1.5, zorder=4)
    for t in (1, 2):
        v = ((final.pred_time - final.accident_time).abs() <= t).mean()
        ax.annotate(f"{v:.0%}", (t, v), xytext=(-8, 8), textcoords="offset points", ha="right", fontsize=10)
    ax.legend([plt.Line2D([], [], color=c, lw=2, ls=ls) for _, _, c, ls in series], [n for n, *_ in series],
              loc="lower right")
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Time error (s)")
    ax.set_ylabel("Clips within error")
    ax.set_title("Timing accuracy" + UP, pad=10)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    finish(fig, "2_timing_error_curve")


# --------------------------------------------------------------------------- 3. timing by clip length
def timing_by_length(final, r2, base):
    bins = [(0, 10, r"$\leq$ 10 s"), (10, 20, "10–20 s"), (20, 1e9, "> 20 s")]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    w = 0.26
    handles = []
    for i, (d, c) in enumerate(((base, BASE), (r2, ROUND2), (final, FINAL))):
        d = d.merge(final[["clip_id"]], on="clip_id")
        dur = d.dur if "dur" in d else final.set_index("clip_id").loc[d.clip_id, "dur"].values
        vals = [((d.pred_time - d.accident_time).abs()[(dur > lo) & (dur <= hi)] <= 1).mean() for lo, hi, _ in bins]
        bars = ax.bar(np.arange(3) + (i - 1) * (w + 0.02), vals, w, color=c, zorder=2)
        label_bars(ax, bars)
        handles.append(bars)
    n = [((final.dur > lo) & (final.dur <= hi)).sum() for lo, hi, _ in bins]
    ax.set_xticks(range(3), [f"{l}\n{k} clips" for (_, _, l), k in zip(bins, n)])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.62)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_title("Timing by clip length" + UP, pad=10)
    ax.set_ylabel("Within 1 s")
    legend_below(fig, handles, ["Baseline", "Round 2", "Final"], 3, y=-0.04)
    finish(fig, "3_timing_by_clip_length")


# --------------------------------------------------------------------------- 4. confusion matrix
def confusion(final):
    cm = np.zeros((5, 5), int)
    for y, p in zip(final.label, final.pred_label):
        cm[y, p] += 1
    norm = cm / cm.sum(1, keepdims=True)
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#c9d9ec", BLUE, "#1f3f66"])
    fig, ax = plt.subplots(figsize=(5.6, 4.9))
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(5):
        for j in range(5):
            dark = norm[i, j] > 0.45
            ax.text(j, i - 0.1, f"{norm[i, j]:.0%}", ha="center", va="center", fontsize=12,
                    color="white" if dark else INK)
            ax.text(j, i + 0.22, f"{cm[i, j]}", ha="center", va="center", fontsize=8.5,
                    color="#e8eef6" if dark else MUTED)
    labels = [NAMES[c] for c in CLASSES]
    ax.set_xticks(range(5), labels, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(5), [f"{l}  ({n})" for l, n in zip(labels, cm.sum(1))])
    ax.tick_params(length=0)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix", pad=10)
    finish(fig, "4_confusion_matrix")


# --------------------------------------------------------------------------- 5. per-class F1
def per_class(final, r2, base):
    from sklearn.metrics import f1_score
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    w = 0.36
    handles = []
    for i, (d, c) in enumerate(((r2, ROUND2), (final, FINAL))):
        f = f1_score(d.label, d.pred_label, average=None, labels=range(5), zero_division=0)
        bars = ax.bar(np.arange(5) + (i - 0.5) * (w + 0.02), f, w, color=c, zorder=2)
        label_bars(ax, bars, "{:.2f}")
        handles.append(bars)
    n = np.bincount(final.label, minlength=5)
    ax.set_xticks(range(5), [f"{NAMES[c]}\n{k} clips" for c, k in zip(CLASSES, n)])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.8)
    ax.set_title("F1 by crash type" + UP, pad=10)
    legend_below(fig, handles, ["Round 2", "Final"], 2, y=-0.04)
    finish(fig, "5_per_class_f1")


# --------------------------------------------------------------------------- 6. what each change bought
# Long-val numbers are printed by `python long_val.py <runs>` (5-fold ensembles; val padded to ~26.5 s with
# pre-crash frames from other val clips). They are not saved to disk, so they are copied here.
STEPS = ["ResNet-18", "DINOv2", "+ Stitch\n(half)", "+ Stitch\n(all)", "+ GRU"]
LONG_VAL = dict(f1=[0.286, 0.378, 0.359, 0.387, 0.387], t1=[0.260, 0.219, 0.315, 0.329, 0.384],
                mae=[4.89, 4.93, 3.11, 3.02, 2.55])


def development(final, r2):
    test = dict(f1=[summarize(r2)["macro_f1"], summarize(final)["macro_f1"]],
                t1=[summarize(r2)["time_within_1s"], summarize(final)["time_within_1s"]],
                mae=[summarize(r2)["time_mae"], summarize(final)["time_mae"]])
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.9), gridspec_kw=dict(wspace=0.3))
    x = np.arange(len(STEPS))
    for ax, (key, title) in zip(axs, (("f1", "Type F1" + UP), ("t1", "Within 1 s" + UP),
                                     ("mae", "Time error (s)" + DOWN))):
        ax.plot(x, LONG_VAL[key], "-", color=RED, lw=1.8, zorder=2)
        ax.plot(x, LONG_VAL[key], "o", ms=8, color=RED, mec="white", mew=1.5, zorder=3)
        ax.plot([0, len(STEPS) - 1], test[key], "D", ms=7.5, color=BLUE, mec="white", mew=1.5, zorder=4)
        ax.set_xticks(x, STEPS, fontsize=10)
        ax.tick_params(axis="x", length=4, color="#888888")
        ax.set_title(title, pad=10)
        if key != "mae":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0) if key == "t1"
                                         else matplotlib.ticker.FormatStrFormatter("%.2f"))
            ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05 if key == "t1" else 0.02))
        lo, hi = min(LONG_VAL[key] + test[key]), max(LONG_VAL[key] + test[key])
        ax.set_ylim(lo - 0.12 * (hi - lo), hi + 0.12 * (hi - lo))
    h1 = plt.Line2D([], [], color=RED, marker="o", ms=8, mec="white", mew=1.5, lw=1.8)
    h2 = plt.Line2D([], [], color=BLUE, marker="D", ms=7.5, mec="white", mew=1.5, lw=0)
    legend_below(fig, [h1, h2], ["Long val", "Test"], 2, y=-0.08)
    finish(fig, "6_development")


# --------------------------------------------------------------------------- 7. boxes: timing is the bottleneck
def box_bottleneck(base):
    rep = json.load(open(RESULTS / "final_box_report.json"))["test"]
    rows = [("Average box", summarize(base)["box_miou"], GRAY),
            ("CNN", rep["cnn_only"]["box_miou"], RED),
            ("YOLO", rep["yolo_selector@pred_time"]["box_miou"], RED),
            ("YOLO, true time", rep["yolo_selector@gt_time"]["box_miou"], BLUE),
            ("Best YOLO box, true time", rep["oracle_candidate@gt_time"]["box_miou"], BLUE)]
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], 0.6, color=[r[2] for r in rows], zorder=2)
    for yi, (_, v, _) in zip(y, rows):
        ax.text(v + 0.008, yi, f"{v:.3f}", va="center", fontsize=10)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 0.65)
    ax.set_title("Box accuracy (mIoU)" + UP, pad=10)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GRAY, RED, BLUE)]
    finish(fig, "7_box_timing_bottleneck")


# --------------------------------------------------------------------------- 8. example time curves
def time_curves(final):
    curves = np.load(RESULTS / "final_test_timeprob.npz")
    d = final.assign(err=(final.pred_time - final.accident_time).abs(), ok=final.pred_label == final.label)
    d = d[d.dur.between(12, 35)]
    rng = np.random.default_rng(3)
    pick = pd.concat([d[(d.err < 0.4) & d.ok].sample(3, random_state=1),
                      d[(d.err < 0.6) & ~d.ok].sample(1, random_state=1),
                      d[(d.err > 3) & d.ok].sample(2, random_state=1)])
    fig, axs = plt.subplots(2, 3, figsize=(12, 5.2), gridspec_kw=dict(hspace=0.55, wspace=0.12))
    for ax, r in zip(axs.flat, pick.itertuples()):
        t, p = curves[r.clip_id]
        ax.fill_between(t, p, color="#d9d9d9", lw=0, zorder=1)
        ax.plot(t, p, color=INK, lw=1.2, zorder=2)
        ax.axvline(r.accident_time, color=GREEN, lw=2, zorder=3)
        ax.axvline(r.pred_time, color=RED, lw=2, ls=(0, (3, 2)), zorder=4)
        ax.set_xlim(0, t[-1])
        ax.set_ylim(0, p.max() * 1.12)
        ax.set_yticks([])
        ax.grid(False)
        true = NAMES[CLASSES[r.label]]
        title = f"{true}, {r.err:.1f} s off" if r.ok else f"{true}, predicted {NAMES[CLASSES[r.pred_label]]}"
        ax.set_title(title, fontsize=11, pad=6)
    for ax in axs[1]:
        ax.set_xlabel("Time (s)")
    h = [plt.Line2D([], [], color=INK, lw=1.2), plt.Line2D([], [], color=GREEN, lw=2),
         plt.Line2D([], [], color=RED, lw=2, ls=(0, (3, 2)))]
    legend_below(fig, h, ["Crash probability", "True time", "Predicted time"],
                 3, y=0.0)
    finish(fig, "8_example_time_curves")


# --------------------------------------------------------------------------- 9. model diagram
def diagram():
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    def box(x, y, w, h, title, sub, edge=INK, fill="#f6f6f6"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fill, ec=edge, lw=1.2))
        ax.text(x + w / 2, y + h / 2 + (0.16 if sub else 0), title, ha="center", va="center", fontsize=12)
        if sub:
            ax.text(x + w / 2, y + h / 2 - 0.2, sub, ha="center", va="center", fontsize=9.5, color=MUTED)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#777777", lw=1.2,
                                                          shrinkA=0, shrinkB=0))

    box(0.1, 1.4, 1.7, 0.9, "CCTV clip", "4 fps")
    box(2.3, 1.4, 2.1, 0.9, "DINOv2 ViT-B/14", "frozen")
    box(4.9, 1.4, 2.2, 0.9, "Temporal model", "transformer + GRU")
    box(7.7, 2.55, 2.0, 0.8, "Crash type", "5 classes", edge=RED)
    box(7.7, 1.45, 2.0, 0.8, "Crash time", "curve peak", edge=RED)
    box(7.7, 0.35, 2.0, 0.8, "Box", "", edge=RED)
    box(10.1, 0.35, 1.85, 0.8, "YOLOv8", "car detector", edge=BLUE)
    arrow(1.8, 1.85, 2.3, 1.85)
    arrow(4.4, 1.85, 4.9, 1.85)
    for yy in (2.95, 1.85, 0.75):
        arrow(7.1, 1.85, 7.7, yy)
    arrow(9.7, 0.75, 10.1, 0.75)
    ax.annotate("", (10.6, 1.15), (9.7, 1.85), arrowprops=dict(arrowstyle="-|>", color="#777777", lw=1.0,
                                                            ls=(0, (3, 2)), connectionstyle="arc3,rad=-0.25"))
    finish(fig, "9_model_diagram")


# --------------------------------------------------------------------------- 10-12. rounds 1 and 2
# Numbers from work/NOTES (round 1: transformer_both_grid_s0; round 2: mean of 2 seeds on the clean 73-clip val).
ROUND1 = dict(val=[0.57, 0.43, 0.47], test=[0.376, 0.218, 0.312])
ROUND2_MODELS = {"MLP": (0.436, 0.233), "TCN": (0.404, 0.384), "GRU": (0.363, 0.473), "Transformer": (0.421, 0.521)}
ROUND2_ABL = {"Real + sim": (0.421, 0.521, 0.096), "Global pool": (0.449, 0.452, 0.059),
              "Real only": (0.415, 0.418, 0.104), "Sim only": (0.222, 0.226, 0.067)}


def two_metric_bars(ax, names, a, b, ca, cb):
    w = 0.36
    x = np.arange(len(names))
    h1 = ax.bar(x - w / 2 - 0.01, a, w, color=ca, zorder=2)
    h2 = ax.bar(x + w / 2 + 0.01, b, w, color=cb, zorder=2)
    label_bars(ax, h1, "{:.2f}")
    label_bars(ax, h2, "{:.0%}")
    ax.set_xticks(x, names)
    ax.tick_params(axis="x", length=0)
    return h1, h2


def round1():
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    names = ["Accuracy", "Type F1", "Time within 1 s"]
    w = 0.36
    x = np.arange(3)
    h1 = ax.bar(x - w / 2 - 0.01, ROUND1["val"], w, color=GRAY, zorder=2)
    h2 = ax.bar(x + w / 2 + 0.01, ROUND1["test"], w, color=RED, zorder=2)
    label_bars(ax, h1, "{:.2f}")
    label_bars(ax, h2, "{:.2f}")
    ax.set_xticks(x, names)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.68)
    ax.set_title("Round 1", pad=10)
    legend_below(fig, [h1, h2], ["Val", "Test"], 2, y=-0.02)
    finish(fig, "10_round1_leak")


def round2_models():
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    n = list(ROUND2_MODELS)
    h = two_metric_bars(ax, n, [v[0] for v in ROUND2_MODELS.values()], [v[1] for v in ROUND2_MODELS.values()],
                        BLUE, GOLD)
    ax.set_ylim(0, 0.65)
    ax.set_title("Round 2: models", pad=10)
    legend_below(fig, list(h), ["Type F1", "Within 1 s"], 2, y=-0.02)
    finish(fig, "11_round2_models")


def round2_ablations():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw=dict(width_ratios=[2.2, 1], wspace=0.22))
    n = list(ROUND2_ABL)
    h = two_metric_bars(axs[0], n, [v[0] for v in ROUND2_ABL.values()], [v[1] for v in ROUND2_ABL.values()],
                        BLUE, GOLD)
    axs[0].set_ylim(0, 0.65)
    axs[0].set_title("Round 2: ablations", pad=10)
    b = axs[1].bar(np.arange(4), [v[2] for v in ROUND2_ABL.values()], 0.6,
                   color=[RED, GRAY, GRAY, GRAY], zorder=2)
    label_bars(axs[1], b, "{:.3f}", dy=0.003)
    axs[1].set_xticks(range(4), ["Real +\nsim", "Global\npool", "Real\nonly", "Sim\nonly"])
    axs[1].tick_params(axis="x", length=0)
    axs[1].set_ylim(0, 0.13)
    axs[1].set_title("Box mIoU", pad=10)
    legend_below(fig, list(h), ["Type F1", "Within 1 s"], 2, y=-0.02)
    finish(fig, "12_round2_ablations")


# --------------------------------------------------------------------------- 13-15. approach 2 (3D CNN) and comparison
# 3D CNN numbers from experiments/3dcnn_sweep.md on the feat--3dcnn branch (val, 73 clips, one seed each).
SWEEP = {"Default": (0.282, 4.00), "Wide": (0.289, 4.01), "Temporal": (0.297, 2.54), "Hi-res": (0.315, 3.82),
         "Deeper": (0.318, 3.14), "3-stage": (0.343, 3.13)}
# Test set (1,520 clips). Approach 1 = final ensemble (box with the YOLO selector); Approach 2 = 3-stage 3D CNN
# (box head alone), from experiments/3dcnn_test_results.md on feat--3dcnn.
COMPARE = {"Accuracy": (0.512, 0.355), "Type F1": (0.317, 0.219), "Within 1 s": (0.376, 0.324),
           "Within 2 s": (0.593, 0.459), "Box mIoU": (0.094, 0.061)}
COMPARE_TIME = {"Median": (1.55, 2.47), "Mean": (2.61, 4.97)}


def diagram_3dcnn():
    fig, ax = plt.subplots(figsize=(10.5, 3.0))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.0)
    ax.axis("off")

    def box(x, y, w, h, title, sub, edge=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc="#f6f6f6", ec=edge, lw=1.2))
        ax.text(x + w / 2, y + h / 2 + (0.16 if sub else 0), title, ha="center", va="center", fontsize=12)
        if sub:
            ax.text(x + w / 2, y + h / 2 - 0.2, sub, ha="center", va="center", fontsize=9.5, color=MUTED)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#777777", lw=1.2, shrinkA=0, shrinkB=0))

    box(0.1, 1.05, 1.9, 0.9, "Raw frames", "4 fps, 112×200")
    box(2.5, 1.05, 2.6, 0.9, "3D conv stages", "trained from scratch")
    box(5.6, 1.05, 2.1, 0.9, "Per-frame features", "time never shrunk")
    box(8.4, 2.05, 2.0, 0.75, "Crash type", "", edge=BLUE)
    box(8.4, 1.12, 2.0, 0.75, "Crash time", "", edge=BLUE)
    box(8.4, 0.2, 2.0, 0.75, "Box", "", edge=BLUE)
    arrow(2.0, 1.5, 2.5, 1.5)
    arrow(5.1, 1.5, 5.6, 1.5)
    for yy in (2.42, 1.5, 0.58):
        arrow(7.7, 1.5, 8.4, yy)
    finish(fig, "13_3dcnn_diagram")


def sweep_3dcnn():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(wspace=0.25))
    n = list(SWEEP)
    col = [BLUE if k == "3-stage" else GRAY for k in n]
    b = axs[0].bar(range(6), [v[0] for v in SWEEP.values()], 0.6, color=col, zorder=2)
    label_bars(axs[0], b, "{:.3f}", dy=0.004)
    axs[0].set_ylim(0, 0.4)
    axs[0].set_title("Val score" + UP, pad=10)
    b = axs[1].bar(range(6), [v[1] for v in SWEEP.values()], 0.6, color=col, zorder=2)
    label_bars(axs[1], b, "{:.1f}", dy=0.05)
    axs[1].set_ylim(0, 4.8)
    axs[1].set_title("Time error (s)" + DOWN, pad=10)
    for ax in axs:
        ax.set_xticks(range(6), n)
        ax.tick_params(axis="x", length=0)
    finish(fig, "14_3dcnn_sweep")


def compare_approaches():
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw=dict(width_ratios=[3, 1.1], wspace=0.2))
    n = list(COMPARE)
    w = 0.36
    x = np.arange(len(n))
    h1 = axs[0].bar(x - w / 2 - 0.01, [v[0] for v in COMPARE.values()], w, color=RED, zorder=2)
    h2 = axs[0].bar(x + w / 2 + 0.01, [v[1] for v in COMPARE.values()], w, color=BLUE, zorder=2)
    for hs in (h1, h2):
        for bb, k in zip(hs, n):
            fmt = "{:.0%}" if k in ("Accuracy", "Within 1 s", "Within 2 s") else "{:.2f}" if k == "Type F1" else "{:.3f}"
            axs[0].text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.012, fmt.format(bb.get_height()),
                        ha="center", va="bottom", fontsize=9.5)
    axs[0].set_xticks(x, n)
    axs[0].tick_params(axis="x", length=0)
    axs[0].set_ylim(0, 0.75)
    axs[0].set_title("Type, timing and box" + UP, pad=10)
    t = list(COMPARE_TIME)
    x = np.arange(2)
    a = axs[1].bar(x - w / 2 - 0.01, [v[0] for v in COMPARE_TIME.values()], w, color=RED, zorder=2)
    b = axs[1].bar(x + w / 2 + 0.01, [v[1] for v in COMPARE_TIME.values()], w, color=BLUE, zorder=2)
    label_bars(axs[1], a, "{:.1f} s", dy=0.05)
    label_bars(axs[1], b, "{:.1f} s", dy=0.05)
    axs[1].set_xticks(x, t)
    axs[1].tick_params(axis="x", length=0)
    axs[1].set_ylim(0, 5.8)
    axs[1].set_title("Time error" + DOWN, pad=10)
    legend_below(fig, [h1, h2], ["Approach 1: DINOv2 + transformer/GRU", "Approach 2: 3D CNN"], 2, y=-0.02)
    finish(fig, "15_approach_comparison")


def main():
    df, te, final, r2, base = load()
    results_vs_baselines(final, r2, base)
    timing_cdf(final, r2, base)
    timing_by_length(final, r2, base)
    confusion(final)
    per_class(final, r2, base)
    development(final, r2)
    box_bottleneck(base)
    time_curves(final)
    diagram()
    round1()
    round2_models()
    round2_ablations()
    diagram_3dcnn()
    sweep_3dcnn()
    compare_approaches()


if __name__ == "__main__":
    main()
