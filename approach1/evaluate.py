"""Final report for a trained model: metrics, inference speed and figures.

  python evaluate.py --name transformer_both_grid_s1 --split test
  python evaluate.py --name transformer_both_grid_s1 --split test --boxes main_test_final.csv
  python evaluate.py --name final --split test --boxes final_test_final.csv --ckpts r3_dino_tf_stitch1_f{0..4} r3_dino_gru_stitch_f{0..4}

Run train.py --test first to get the predictions. --boxes swaps in the YOLO boxes from yolo_boxes.py.
"""
import argparse
import json
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report

from config import INDEX, RESULTS, MODELS, FRAMES, CLASSES, BACKBONES
from extract_features import pick_device, build_backbone
from metrics import summarize, box_iou
from models import Net


def timecurves(d, probs, path, n=12, seed=0):
    d = d.sample(min(n, len(d)), random_state=seed)
    fig, axs = plt.subplots(len(d) // 3, 3, figsize=(13, 2.2 * (len(d) // 3)), squeeze=False)
    for ax, r in zip(axs.flat, d.itertuples()):
        t, p = probs[r.clip_id]
        ax.plot(t, p, lw=1.2, color="0.25")
        ax.axvline(r.accident_time, color="tab:green", lw=1.5, label="true")
        ax.axvline(r.pred_time, color="tab:red", ls="--", lw=1.2, label="predicted")
        ok = "OK" if r.pred_label == r.label else f"pred {CLASSES[r.pred_label]}"
        ax.set_title(f"{r.clip_id[:22]}  {CLASSES[r.label]} ({ok})  |dt|={abs(r.pred_time - r.accident_time):.2f}s",
                     fontsize=8)
        ax.set_xlim(t[0], t[-1]); ax.tick_params(labelsize=7)
    axs.flat[0].legend(fontsize=7)
    fig.supxlabel("time (s)"); fig.supylabel("P(accident at frame)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def confusion(cm, path):
    cm = np.asarray(cm)
    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30); ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def draw(r, probs):
    # frame at the predicted time, true box in green, predicted box in red
    t, _ = probs[r.clip_id]
    k = int(np.argmin(np.abs(t - r.pred_time)))
    img = cv2.imread(str(FRAMES / r.clip_id / f"{k:05d}.jpg"))[:, :, ::-1].copy()
    H, W = img.shape[:2]
    for (x1, y1, x2, y2), c in (((r.x1, r.y1, r.x2, r.y2), (0, 200, 0)), ((r.px1, r.py1, r.px2, r.py2), (230, 0, 0))):
        cv2.rectangle(img, (int(x1 * W), int(y1 * H)), (int(x2 * W), int(y2 * H)), c, 2)
    return img


def failures(d, probs, path, k=4):
    d = d.assign(dt=(d.pred_time - d.accident_time).abs(),
                 conf=d[[f"p_{c}" for c in CLASSES]].max(axis=1))
    worst_t = d.nlargest(k, "dt")
    wrong = d[d.pred_label != d.label].nlargest(k, "conf")
    worst_b = d[d.dt <= 1].nsmallest(k, "iou")
    rows = [("time", worst_t), ("type", wrong), ("box", worst_b)]
    fig, axs = plt.subplots(3, k, figsize=(3.4 * k, 7.2), squeeze=False)
    for i, (kind, sub) in enumerate(rows):
        for j in range(k):
            ax = axs[i, j]; ax.axis("off")
            if j >= len(sub):
                continue
            r = sub.iloc[j]
            ax.imshow(draw(r, probs))
            ax.set_title(f"[{kind}] {r.clip_id[:20]}\ntrue {CLASSES[r.label]} @{r.accident_time:.1f}s | "
                         f"pred {CLASSES[r.pred_label]} ({r.conf:.2f}) @{r.pred_time:.1f}s\nIoU {r.iou:.2f}",
                         fontsize=7)
    fig.suptitle("Failure cases: frame at the predicted time, GT box green, predicted box red", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


@torch.no_grad()
def inference_time(ckpts, d, device, n=200):
    """ckpts: one checkpoint name, or several for an ensemble (head time is summed, backbone runs once)."""
    models = []
    for name in ckpts:
        a = (ck := torch.load(MODELS / f"{name}.pt", map_location=device))["args"]
        pool, feats = a.get("pool", "grid"), a.get("feats", "resnet18")
        feat_dir, in_dim = BACKBONES[feats]
        m = Net(a["model"], cells=15 if pool == "grid" else 1, d=a["d"], drop=a["drop"], in_dim=in_dim).to(device).eval()
        m.load_state_dict(ck["state"])
        models.append(m)
    sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(device.type, lambda: None)
    ids = d.clip_id.sample(min(n, len(d)), random_state=0)
    clips = []
    for cid in ids:
        f = torch.from_numpy(np.load(feat_dir / f"{cid}.npy").astype(np.float32))
        if pool == "global":
            f = f.mean((2, 3), keepdim=True)
        clips.append(f)
    head_ms, frames = [], 0
    for i, f in enumerate(clips):
        x = f[None].to(device)
        m = torch.ones(1, len(f), dtype=torch.bool, device=device)
        t = torch.arange(len(f), device=device, dtype=torch.float32)[None] / 4
        sync(); t0 = time.perf_counter()
        for model in models:
            out = model(x, m, t); model.box_at(out, out["time_prob"].argmax(1))
        sync()
        if i >= 5:  # skip warm-up
            head_ms.append(1000 * (time.perf_counter() - t0)); frames += len(f)
    body = build_backbone(device, feats)
    x = torch.rand(64, 3, 180, 320, device=device)
    for _ in range(3):
        body(x)
    sync(); t0 = time.perf_counter()
    for _ in range(10):
        body(x)
    sync()
    bb_ms = 1000 * (time.perf_counter() - t0) / 640
    mean_T = np.mean([len(f) for f in clips])
    return dict(device=str(device), head_ms_per_clip=float(np.mean(head_ms)),
                backbone_ms_per_frame=float(bb_ms), mean_frames_per_clip=float(mean_T),
                total_ms_per_clip=float(np.mean(head_ms) + bb_ms * mean_T),
                realtime_factor=float((mean_T / 4) / ((np.mean(head_ms) + bb_ms * mean_T) / 1000)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--boxes", default="", help="CSV in results/ with boxes to use instead of the model's")
    ap.add_argument("--ckpts", nargs="+", default=None, help="checkpoints to time (default: --name)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    df = pd.read_csv(INDEX)
    pred = pd.read_csv(RESULTS / f"{args.name}_{args.split}_pred.csv")
    if args.boxes:
        b = pd.read_csv(RESULTS / args.boxes)[["clip_id", "px1", "py1", "px2", "py2"]]
        pred = pred.drop(columns=["px1", "py1", "px2", "py2"]).merge(b, on="clip_id")
    d = pred.merge(df, on="clip_id")
    d["iou"] = box_iou(d[["px1", "py1", "px2", "py2"]].values, d[["x1", "y1", "x2", "y2"]].values)
    probs = dict(np.load(RESULTS / f"{args.name}_{args.split}_timeprob.npz"))

    rep = dict(summary=summarize(d),
               classification_report=classification_report(d.label, d.pred_label, labels=range(len(CLASSES)),
                                                            target_names=CLASSES, output_dict=True, zero_division=0),
               inference=inference_time(args.ckpts or [args.name], d, pick_device(args.device)))
    tag = f"{args.name}_{args.split}{'_yolo' if args.boxes else ''}"
    json.dump(rep, open(RESULTS / f"{tag}_report.json", "w"), indent=1)

    print(classification_report(d.label, d.pred_label, labels=range(len(CLASSES)), target_names=CLASSES,
                                digits=3, zero_division=0))
    for k, v in rep["summary"].items():
        if k != "confusion":
            print(f"{k:18s} {v:.3f}" if isinstance(v, float) else f"{k:18s} {v}")
    print("inference:", {k: round(v, 2) if isinstance(v, float) else v for k, v in rep["inference"].items()})

    timecurves(d, probs, RESULTS / f"{tag}_timecurves.png")
    confusion(rep["summary"]["confusion"], RESULTS / f"{tag}_confusion.png")
    failures(d, probs, RESULTS / f"{tag}_failures.png")
    print(f"wrote {tag}_report.json and figures to {RESULTS}")


if __name__ == "__main__":
    main()
