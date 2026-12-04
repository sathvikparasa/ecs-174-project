"""Step 5: accident bounding box = pretrained YOLO detections + learned selector.

detect  : run pretrained YOLOv8 (COCO) on full-res frames
          - train clips: frame at the GT accident time (keyframes/) -> selector training data
          - val/test   : frame at the CNN-*predicted* accident time (decoded from the video)
                         and at the GT time (to report box quality with oracle time)
fit     : candidate boxes = single detections + unions of touching detection pairs + the CNN box;
          a gradient-boosted regressor predicts IoU(candidate, GT); trained on out-of-fold CNN preds
eval    : pick the best-scoring candidate per clip; report against CNN-only and baselines

Usage:
  python yolo_boxes.py detect --set train --n_syn 800
  python yolo_boxes.py detect --set eval --pred main
  python yolo_boxes.py fit --oof oof
  python yolo_boxes.py eval --pred main
"""
import argparse
import json
import pickle

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from tqdm import tqdm

from config import (DATA, FRAMES, KEYFRAMES, INDEX, RESULTS, MODELS, WEIGHTS, YOLO_WEIGHTS,
                    YOLO_CLASSES, KEYFRAME_MAX_W)
from metrics import box_iou, summarize

DET_DIR = RESULTS / "detections"
DET_DIR.mkdir(parents=True, exist_ok=True)
IMGSZ = 1280
MAX_DETS = 25


def load_yolo():
    from ultralytics import YOLO
    p = WEIGHTS / YOLO_WEIGHTS
    m = YOLO(str(p) if p.exists() else YOLO_WEIGHTS)
    if not p.exists() and (WEIGHTS.parent / YOLO_WEIGHTS).exists():
        (WEIGHTS.parent / YOLO_WEIGHTS).rename(p)
    return m


def run_yolo(model, img):
    h, w = img.shape[:2]
    r = model.predict(img, imgsz=IMGSZ, conf=0.05, iou=0.6, classes=YOLO_CLASSES, verbose=False)[0]
    b = r.boxes
    xyxy = b.xyxy.numpy() / np.array([w, h, w, h])
    return np.concatenate([xyxy, b.conf.numpy()[:, None], b.cls.numpy()[:, None]], 1).astype(np.float32)


def read_frame_at(video, t, all_ts):
    """Decode the frame whose timestamp is closest to t (sequential grab: exact for VFR)."""
    k = int(np.argmin(np.abs(all_ts - t)))
    cap = cv2.VideoCapture(str(DATA / video))
    for _ in range(k):
        cap.grab()
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    h, w = frame.shape[:2]
    if w > KEYFRAME_MAX_W:
        frame = cv2.resize(frame, (KEYFRAME_MAX_W, int(h * KEYFRAME_MAX_W / w)), interpolation=cv2.INTER_AREA)
    return frame


def cmd_detect(args):
    df = pd.read_csv(INDEX)
    model = load_yolo()
    if args.set == "train":
        tr = df[df.split == "train"]
        tr = pd.concat([tr[tr.source == "real"], tr[tr.source == "synthetic"].sample(args.n_syn, random_state=0)])
        out = DET_DIR / "train_gt.pkl"
        dets = pickle.load(open(out, "rb")) if out.exists() else {}
        for cid in tqdm(tr.clip_id):
            if cid in dets:
                continue
            img = cv2.imread(str(KEYFRAMES / f"{cid}.jpg"))
            if img is not None:
                dets[cid] = run_yolo(model, img)
            if len(dets) % 200 == 0:
                pickle.dump(dets, open(out, "wb"))
        pickle.dump(dets, open(out, "wb"))
    else:
        preds = pd.concat([pd.read_csv(RESULTS / f"{args.pred}_{s}_pred.csv") for s in ("val", "test")])
        ev = df[df.split.isin(["val", "test"])].merge(preds[["clip_id", "pred_time"]], on="clip_id")
        out_p, out_g = DET_DIR / f"{args.pred}_predtime.pkl", DET_DIR / "eval_gt.pkl"
        dp = pickle.load(open(out_p, "rb")) if out_p.exists() else {}
        dg = pickle.load(open(out_g, "rb")) if out_g.exists() else {}
        for i, r in enumerate(tqdm(ev.itertuples(), total=len(ev))):
            if r.clip_id not in dg:
                img = cv2.imread(str(KEYFRAMES / f"{r.clip_id}.jpg"))
                if img is not None:
                    dg[r.clip_id] = run_yolo(model, img)
            if r.clip_id not in dp:
                all_ts = np.load(FRAMES / r.clip_id / "meta.npz")["all_ts"]
                img = read_frame_at(r.video, r.pred_time, all_ts)
                if img is not None:
                    dp[r.clip_id] = run_yolo(model, img)
            if i % 100 == 0:
                pickle.dump(dp, open(out_p, "wb")); pickle.dump(dg, open(out_g, "wb"))
        pickle.dump(dp, open(out_p, "wb")); pickle.dump(dg, open(out_g, "wb"))


# --------------------------------------------------------------------------- candidates
def candidates(dets, cnn_box, time_conf):
    """Return (boxes (K,4), features (K,F)). Candidate 0 is always the CNN box."""
    cnn_box = np.asarray(cnn_box, np.float32)
    d = dets[np.argsort(-dets[:, 4])][:MAX_DETS] if len(dets) else np.zeros((0, 6), np.float32)
    boxes, info = [cnn_box], [(1.0, 1.0, -1, -1, 0, 0, 0.0)]  # conf, conf2, cls1, cls2, is_pair, is_cnn flag handled below
    n = len(d)
    for i in range(n):
        boxes.append(d[i, :4]); info.append((d[i, 4], d[i, 4], d[i, 5], d[i, 5], 0, 1, 0.0))
    for i in range(n):
        for j in range(i + 1, n):
            a, b = d[i, :4], d[j, :4]
            gap_x = max(a[0], b[0]) - min(a[2], b[2])
            gap_y = max(a[1], b[1]) - min(a[3], b[3])
            s = min(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
            if max(gap_x, gap_y) < 0.5 * s:  # touching / overlapping / nearly touching
                u = np.array([min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])], np.float32)
                pair_iou = box_iou(a[None], b[None])[0]
                boxes.append(u); info.append((min(d[i, 4], d[j, 4]), max(d[i, 4], d[j, 4]), d[i, 5], d[j, 5], 1, 1, pair_iou))
    boxes = np.stack(boxes)
    K = len(boxes)
    iou_cnn = box_iou(boxes, np.repeat(cnn_box[None], K, 0))
    c = (boxes[:, :2] + boxes[:, 2:]) / 2
    cc = (cnn_box[:2] + cnn_box[2:]) / 2
    wh = np.clip(boxes[:, 2:] - boxes[:, :2], 1e-4, None)
    cwh = np.clip(cnn_box[2:] - cnn_box[:2], 1e-4, None)
    dist = np.hypot(*(c - cc).T)
    inter = (np.clip(np.minimum(boxes[:, 2], cnn_box[2]) - np.maximum(boxes[:, 0], cnn_box[0]), 0, None) *
             np.clip(np.minimum(boxes[:, 3], cnn_box[3]) - np.maximum(boxes[:, 1], cnn_box[1]), 0, None))
    # max overlap of each candidate with the other single detections (collisions -> overlapping boxes)
    if n:
        ov = box_iou(np.repeat(boxes, n, 0), np.tile(d[:, :4], (K, 1))).reshape(K, n)
        ov[ov > 0.95] = 0
        max_ov = ov.max(1)
    else:
        max_ov = np.zeros(K)
    info = np.array(info, np.float32)
    feats = np.column_stack([
        np.arange(K) == 0, info[:, 4], info[:, 0], info[:, 1], info[:, 2], info[:, 3], info[:, 6],
        boxes, c, wh, np.log(wh[:, 0] * wh[:, 1]), wh[:, 0] / wh[:, 1],
        iou_cnn, dist, dist / np.hypot(*cwh), inter / (wh[:, 0] * wh[:, 1]), inter / (cwh[0] * cwh[1]),
        np.log(wh / cwh), np.repeat(cnn_box[None], K, 0), np.full(K, n), np.full(K, time_conf), max_ov,
        # rank of this candidate's IoU with the CNN box among candidates
        (-iou_cnn).argsort().argsort(),
    ]).astype(np.float32)
    return boxes, feats


def build(df_rows, dets, cnn_cols=("px1", "py1", "px2", "py2")):
    X, y, grp, B = [], [], [], []
    for r in df_rows.itertuples():
        if r.clip_id not in dets:
            continue
        cb = [getattr(r, c) for c in cnn_cols]
        boxes, f = candidates(dets[r.clip_id], cb, r.time_conf)
        gt = np.array([[r.x1, r.y1, r.x2, r.y2]], np.float32)
        X.append(f); y.append(box_iou(boxes, np.repeat(gt, len(boxes), 0))); grp += [r.clip_id] * len(boxes); B.append(boxes)
    return np.concatenate(X), np.concatenate(y), np.array(grp), np.concatenate(B)


def cmd_fit(args):
    df = pd.read_csv(INDEX)
    oof = pd.concat([pd.read_csv(f) for f in sorted(RESULTS.glob(f"{args.oof}_f*_oof.csv"))])
    dets = pickle.load(open(DET_DIR / "train_gt.pkl", "rb"))
    rows = oof.merge(df, on="clip_id")
    X, y, g, _ = build(rows, dets)
    w = np.where(pd.Series(g).str.startswith("real__"), 3.0, 1.0)
    reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                        l2_regularization=1.0, random_state=0)
    reg.fit(X, y, sample_weight=w)
    pickle.dump(reg, open(MODELS / "box_selector.pkl", "wb"))
    print(f"fit selector on {len(set(g))} clips / {len(X)} candidates")


def select(reg, X, g, B):
    s = reg.predict(X)
    out = {}
    for cid in pd.unique(g):
        idx = np.where(g == cid)[0]
        out[cid] = B[idx[np.argmax(s[idx])]]
    return out


def cmd_eval(args):
    df = pd.read_csv(INDEX)
    reg = pickle.load(open(MODELS / "box_selector.pkl", "rb"))
    report = {}
    for split in ("val", "test"):
        p = pd.read_csv(RESULTS / f"{args.pred}_{split}_pred.csv").merge(df, on="clip_id")
        res = {"cnn_only": summarize(p)}
        for name, det_file in (("pred_time", f"{args.pred}_predtime.pkl"), ("gt_time", "eval_gt.pkl")):
            dets = pickle.load(open(DET_DIR / det_file, "rb"))
            X, y, g, B = build(p, dets)
            sel = select(reg, X, g, B)
            q = p[p.clip_id.isin(sel)].copy()
            q[["px1", "py1", "px2", "py2"]] = np.stack([sel[c] for c in q.clip_id])
            res[f"yolo_selector@{name}"] = summarize(q)
            # baselines: YOLO box with highest IoU with the CNN box; oracle best candidate
            best_cnn, oracle = {}, {}
            for cid in pd.unique(g):
                idx = np.where(g == cid)[0]
                if len(idx) > 1:
                    ious = box_iou(B[idx[1:]], np.repeat(B[idx[:1]], len(idx) - 1, 0))
                    best_cnn[cid] = B[idx[1 + np.argmax(ious)]]
                else:
                    best_cnn[cid] = B[idx[0]]
                oracle[cid] = B[idx[np.argmax(y[idx])]]
            for bname, bsel in (("yolo_max_iou_with_cnn", best_cnn), ("oracle_candidate", oracle)):
                q2 = q.copy()
                q2[["px1", "py1", "px2", "py2"]] = np.stack([bsel[c] for c in q2.clip_id])
                res[f"{bname}@{name}"] = summarize(q2)
            if name == "pred_time":
                q.to_csv(RESULTS / f"{args.pred}_{split}_final.csv", index=False)
        report[split] = {k: {m: v[m] for m in ("n", "box_miou", "box_iou_gt_0_3", "box_iou_gt_0_5", "center_hit")}
                         for k, v in res.items()}
        print(split)
        print(pd.DataFrame(report[split]).T.round(3).to_string())
    json.dump(report, open(RESULTS / f"{args.pred}_box_report.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["detect", "fit", "eval"])
    ap.add_argument("--set", default="train", choices=["train", "eval"])
    ap.add_argument("--n_syn", type=int, default=800)
    ap.add_argument("--pred", default="main")
    ap.add_argument("--oof", default="oof")
    args = ap.parse_args()
    {"detect": cmd_detect, "fit": cmd_fit, "eval": cmd_eval}[args.cmd](args)
