"""Vehicle tracks around the crash, and motion features for the crash type.

Crash types are mostly about how the two cars move relative to each other
(same direction = rear-end, opposite = head-on, perpendicular = t-bone, glancing = sideswipe),
so we track vehicles with YOLOv8 + ByteTrack in a short window around the crash time,
find the pair that collides, and describe their motion.

  python tracks.py run --split val --time gt                   # track around the true crash time
  python tracks.py run --split test --time pred --pred NAME     # around NAME's predicted time
  python tracks.py feats --split val --time gt                 # -> results/tracks/<split>_<time>_feats.csv
"""
import argparse
import pickle

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import DATA, FRAMES, INDEX, RESULTS, YOLO_CLASSES
from metrics import box_iou
from yolo_boxes import load_yolo

TRACK_DIR = RESULTS / "tracks"
TRACK_DIR.mkdir(parents=True, exist_ok=True)
AFTER, FPS = 1.0, 10      # seconds of motion used after the crash, tracking frame rate
ANCHORS = (-2, -1, 0, 1, 2)  # crash-time guesses tried around a predicted time (s)
WIDTH = 960


def read_window(video, all_ts, t0, t1):
    """Frames with timestamps in [t0, t1], roughly FPS per second. Returns (times, frames)."""
    want = np.arange(max(t0, all_ts[0]), min(t1, all_ts[-1]) + 1e-6, 1 / FPS)
    keep = sorted(set(int(np.argmin(np.abs(all_ts - t))) for t in want))
    if not keep:
        return [], []
    cap = cv2.VideoCapture(str(DATA / video))
    times, frames, k = [], [], 0
    for i in range(keep[-1] + 1):
        if not cap.grab():
            break
        if i == keep[k]:
            ok, f = cap.retrieve()
            if ok:
                h, w = f.shape[:2]
                if w > WIDTH:
                    f = cv2.resize(f, (WIDTH, int(h * WIDTH / w)), interpolation=cv2.INTER_AREA)
                frames.append(f)
                times.append(float(all_ts[i]))
            k += 1
    cap.release()
    return times, frames


def track_clip(model, times, frames):
    """Rows of (t, track_id, x1, y1, x2, y2, conf, cls) with boxes normalised to [0, 1]."""
    if model.predictor is not None and getattr(model.predictor, "trackers", None):
        model.predictor.trackers[0].reset()  # fresh IDs for every clip
    rows = []
    for t, f in zip(times, frames):
        h, w = f.shape[:2]
        r = model.track(f, persist=True, tracker="bytetrack.yaml", imgsz=WIDTH, conf=0.1,
                        classes=YOLO_CLASSES, verbose=False)[0]
        b = r.boxes
        if b.id is None:
            continue
        xyxy = b.xyxy.cpu().numpy() / [w, h, w, h]
        for tid, bx, c, k in zip(b.id.cpu().numpy(), xyxy, b.conf.cpu().numpy(), b.cls.cpu().numpy()):
            rows.append([t, int(tid), *bx, float(c), int(k)])
    return np.array(rows, np.float32).reshape(-1, 8)


def crash_times(df, args):
    if args.time == "gt":
        return dict(zip(df.clip_id, df.accident_time))
    if args.time == "oof":  # held-out predictions of a CV run, for train clips
        pred = pd.concat([pd.read_csv(f) for f in sorted(RESULTS.glob(f"{args.pred}_f*_oof.csv"))])
    else:
        pred = pd.read_csv(RESULTS / f"{args.pred}_{args.split}_pred.csv")
    return dict(zip(pred.clip_id, pred.pred_time))


def set_name(split, time, pred):
    return f"{split}_{time}" + (f"_{pred}" if time != "gt" else "")


def cmd_run(args):
    df = pd.read_csv(INDEX)
    df = df[df.split == args.split]
    if args.source:
        df = df[df.source == args.source]
    if args.limit:
        df = df.sample(min(args.limit, len(df)), random_state=0)
    tc = crash_times(df, args)
    out = TRACK_DIR / f"{set_name(args.split, args.time, args.pred)}.pkl"
    before, after = (2.0, 1.0) if args.time == "gt" else (3.5, 3.0)  # wider when the time is a guess
    done = pickle.load(open(out, "rb")) if out.exists() else {}
    model = load_yolo()
    for i, r in enumerate(tqdm(df.itertuples(), total=len(df), mininterval=30)):
        if r.clip_id in done or r.clip_id not in tc:
            continue
        all_ts = np.load(FRAMES / r.clip_id / "meta.npz")["all_ts"]
        times, frames = read_window(r.video, all_ts, tc[r.clip_id] - before, tc[r.clip_id] + after)
        done[r.clip_id] = dict(tc=tc[r.clip_id], tracks=track_clip(model, times, frames))
        if i % 50 == 0:
            pickle.dump(done, open(out, "wb"))
    pickle.dump(done, open(out, "wb"))
    print(f"{len(done)} clips -> {out}")


# --------------------------------------------------------------------------- motion features
def per_track(tr):
    """{track_id: (times, centers (n, 2), sizes (n,), boxes (n, 4))} for one clip."""
    out = {}
    for tid in np.unique(tr[:, 1]):
        r = tr[tr[:, 1] == tid]
        r = r[np.argsort(r[:, 0])]
        b = r[:, 2:6]
        c = (b[:, :2] + b[:, 2:]) / 2
        s = np.sqrt(np.clip((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-6, None))
        out[tid] = (r[:, 0], c, s, b)
    return out


def gap(a, b):
    """Distance between two boxes in units of their mean size (0 if they overlap)."""
    dx = max(a[0], b[0]) - min(a[2], b[2])
    dy = max(a[1], b[1]) - min(a[3], b[3])
    size = np.sqrt(((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])) / 2) + 1e-6
    return max(dx, dy, 0) / size


def at(trk, t, tol=0.3):
    times = trk[0]
    k = int(np.argmin(np.abs(times - t)))
    return k if abs(times[k] - t) <= tol else None


def velocity(trk, t0, t1):
    """Centre velocity and relative growth rate over [t0, t1], in box sizes per second. NaN if too short."""
    times, c, s, _ = trk
    m = (times >= t0) & (times <= t1)
    if m.sum() < 3:
        return np.full(2, np.nan), np.nan
    tt = times[m] - times[m].mean()
    denom = (tt ** 2).sum() + 1e-6
    v = (tt[:, None] * (c[m] - c[m].mean(0))).sum(0) / denom / s[m].mean()
    g = (tt * (np.log(s[m]) - np.log(s[m]).mean())).sum() / denom
    return v, g


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if not (np.isfinite(na) and np.isfinite(nb)) or na < 1e-3 or nb < 1e-3:
        return np.nan
    return float(a @ b / (na * nb))


def box_at_t(trk, t, tol=0.3):
    k = at(trk, t, tol)
    return None if k is None else trk[3][k]


def iou1(a, b):
    return float(box_iou(np.asarray(a)[None], np.asarray(b)[None])[0])


def track_summary(trk, tc):
    vb, gb = velocity(trk, tc - 1.5, tc)
    va, _ = velocity(trk, tc, tc + AFTER)
    jerk = float(np.linalg.norm(va - vb)) if np.isfinite(va).all() and np.isfinite(vb).all() else np.nan
    return dict(v=vb, grow=gb, v_after=va, jerk=jerk, size=float(trk[2].mean()))


def candidates(trks, tc, hint=None, max_gap=2.0):
    """Every car near the crash time on its own, plus every pair of cars that get close.
    Returns a list of (track ids, box at the crash time, selector features)."""
    near = {tid: trk for tid, trk in trks.items() if at(trk, tc, 0.6) is not None}
    summ = {tid: track_summary(trk, tc) for tid, trk in near.items()}
    out = []

    def common(box, ids):
        f = dict(n_near=len(near), cx=(box[0] + box[2]) / 2, cy=(box[1] + box[3]) / 2,
                 area=(box[2] - box[0]) * (box[3] - box[1]),
                 jerk_max=np.nanmax([summ[i]["jerk"] for i in ids] + [-1]),
                 jerk_min=np.nanmin([summ[i]["jerk"] for i in ids] + [99]),
                 size_min=min(summ[i]["size"] for i in ids), size_max=max(summ[i]["size"] for i in ids))
        if hint is not None:
            f["hint_iou"] = iou1(box, hint)
            f["hint_dist"] = float(np.hypot(f["cx"] - (hint[0] + hint[2]) / 2, f["cy"] - (hint[1] + hint[3]) / 2))
        return f

    for tid, trk in near.items():
        box = trk[3][at(trk, tc, 0.6)]
        out.append(((tid,), box, dict(single=1, **common(box, [tid]))))
    ids = list(near)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            A, B = near[ids[i]], near[ids[j]]
            gaps = [(t, gap(a, b)) for t in np.arange(tc - 1.0, tc + 0.51, 0.1)
                    if (a := box_at_t(A, t, 0.1)) is not None and (b := box_at_t(B, t, 0.1)) is not None]
            if not gaps or min(g for _, g in gaps) > max_gap:
                continue
            g_min = min(g for _, g in gaps)
            g_before = next((g for t, g in gaps if t >= tc - 1.0), np.nan)
            ba, bb = A[3][at(A, tc, 0.6)], B[3][at(B, tc, 0.6)]
            box = np.array([min(ba[0], bb[0]), min(ba[1], bb[1]), max(ba[2], bb[2]), max(ba[3], bb[3])])
            out.append(((ids[i], ids[j]), box, dict(single=0, gap_min=g_min, converge=g_before - g_min,
                                                    pair_iou=iou1(ba, bb), **common(box, [ids[i], ids[j]]))))
    return out


def motion_features(trks, tc, ids):
    """Describe how the chosen car(s) move. A is the bigger (closer) car."""
    trk = sorted((trks[i] for i in ids), key=lambda t: -t[2].mean())
    A, B = trk[0], trk[1] if len(trk) > 1 else None
    f = dict(single=int(B is None))
    vA, gA = velocity(A, tc - 1.5, tc)
    vA2, _ = velocity(A, tc, tc + AFTER)
    sA = np.linalg.norm(vA)
    ka = at(A, tc, 0.6)
    bx = A[3][ka]
    f.update(a_size=float(A[2][ka]), a_aspect=float((bx[2] - bx[0]) / (bx[3] - bx[1] + 1e-6)),
             a_y=float((bx[1] + bx[3]) / 2), a_speed=sA, a_grow=gA, a_turn=cos(vA, vA2),
             a_slow=float(np.linalg.norm(vA2) / (sA + 1e-6)) if np.isfinite(vA2).all() else np.nan)
    if B is None:
        return f
    vB, gB = velocity(B, tc - 1.5, tc)
    vB2, _ = velocity(B, tc, tc + AFTER)
    sB = np.linalg.norm(vB)
    kb = at(B, tc, 0.6)
    bx = B[3][kb]
    d = B[1][kb] - A[1][ka]
    d = d / (np.linalg.norm(d) + 1e-6)
    rel = vB - vA
    f.update(
        b_size=float(B[2][kb]), b_aspect=float((bx[2] - bx[0]) / (bx[3] - bx[1] + 1e-6)), b_y=float((bx[1] + bx[3]) / 2),
        b_speed=sB, b_grow=gB, b_turn=cos(vB, vB2),
        b_slow=float(np.linalg.norm(vB2) / (sB + 1e-6)) if np.isfinite(vB2).all() else np.nan,
        speed_ratio=min(sA, sB) / (max(sA, sB) + 1e-6) if np.isfinite(sA + sB) else np.nan,
        cos_ab=cos(vA, vB), abs_cos_ab=abs(cos(vA, vB)) if np.isfinite(cos(vA, vB)) else np.nan,
        cos_a_d=cos(vA, d), cos_b_d=cos(vB, -d),
        rel_speed=float(np.linalg.norm(rel)), cos_rel_d=cos(rel, d),
        d_x=float(d[0]), d_y=float(d[1]), grow_diff=gA - gB,
    )
    return f


# --------------------------------------------------------------------------- which cars crashed
def load_hints(split, time, cnn, pred):
    """The CNN's crash box per clip, used as a selector feature."""
    if split == "train":  # held-out CV predictions
        d = pd.concat([pd.read_csv(f) for f in sorted(RESULTS.glob(f"{cnn}_f*_oof.csv"))])
        cols = ["gx1", "gy1", "gx2", "gy2"] if time == "gt" else ["px1", "py1", "px2", "py2"]
        return dict(zip(d.clip_id, d[cols].values))
    if time == "pred":
        d = pd.read_csv(RESULTS / f"{pred}_{split}_pred.csv")
        return dict(zip(d.clip_id, d[["px1", "py1", "px2", "py2"]].values))
    folds = [pd.read_csv(RESULTS / f"{cnn}_f{k}_{split}_pred.csv").set_index("clip_id")[["gx1", "gy1", "gx2", "gy2"]]
             for k in range(5)]
    d = sum(folds) / 5
    return dict(zip(d.index, d.values))


def candidate_table(data, hints, df, anchors):
    """One row per (clip, crash-time guess, car or pair). The target is the IoU with the true crash box,
    counted only if the guess is within 1 s of the true time."""
    rows, meta = [], []
    for cid, v in data.items():
        if len(v["tracks"]) == 0:
            continue
        trks = per_track(v["tracks"])
        gt = df.loc[cid, ["x1", "y1", "x2", "y2"]].values.astype(float)
        gt_t = df.loc[cid, "accident_time"]
        for a in anchors:
            t = v["tc"] + a
            for ids, box, f in candidates(trks, t, hints.get(cid)):
                rows.append(dict(offset=a, **f))
                iou = iou1(box, gt)
                meta.append(dict(clip_id=cid, ids=ids, t=t, iou=iou, target=iou * (abs(t - gt_t) <= 1.0),
                                 x1=box[0], y1=box[1], x2=box[2], y2=box[3]))
    return pd.DataFrame(rows), pd.DataFrame(meta)


def pick(meta, score):
    m = meta.assign(score=score)
    return m.loc[m.groupby("clip_id").score.idxmax()]


def features_for(data, chosen):
    rows = []
    for r in chosen.itertuples():
        f = motion_features(per_track(data[r.clip_id]["tracks"]), r.t, r.ids)
        rows.append(dict(clip_id=r.clip_id, sel_t=r.t, sel_score=r.score, ux1=r.x1, uy1=r.y1, ux2=r.x2, uy2=r.y2, **f))
    return pd.DataFrame(rows)


def summary(name, data, ch, M, df):
    ids = list(data)
    iou = pd.Series(ids).map(dict(zip(ch.clip_id, ch.iou))).fillna(0)
    gt_t = df.loc[ids, "accident_time"].values
    t0 = np.array([data[c]["tc"] for c in ids])
    t1 = pd.Series(ids).map(dict(zip(ch.clip_id, ch.t))).fillna(pd.Series(t0)).values
    print(f"{name}: {len(ids)} clips; box mIoU {iou.mean():.3f}, IoU>0.3 {(iou > 0.3).mean():.0%} "
          f"(best possible {M.groupby('clip_id').iou.max().reindex(ids).fillna(0).mean():.3f}); "
          f"time within 1 s {np.mean(np.abs(t0 - gt_t) <= 1):.0%} -> {np.mean(np.abs(t1 - gt_t) <= 1):.0%} after picking")


def cmd_feats(args):
    """Fit the car/time selector on train, then write motion features for train (held-out picks) and the eval set."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold
    df = pd.read_csv(INDEX).set_index("clip_id")
    tr_time = "oof" if args.time != "gt" else "gt"
    anchors = ANCHORS if args.time != "gt" else (0,)
    tr_name = set_name("train", tr_time, args.cnn)
    tr_data = pickle.load(open(TRACK_DIR / f"{tr_name}.pkl", "rb"))
    X, M = candidate_table(tr_data, load_hints("train", tr_time, args.cnn, ""), df, anchors)
    reg = lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                min_samples_leaf=30, random_state=0)
    oof = np.zeros(len(M))
    for a, b in GroupKFold(5).split(X, M.target, df.loc[M.clip_id, "group"].values):
        oof[b] = reg().fit(X.iloc[a], M.target.iloc[a]).predict(X.iloc[b])
    sel = reg().fit(X, M.target)
    ch = pick(M, oof)
    summary(f"{tr_name} (held-out)", tr_data, ch, M, df)
    features_for(tr_data, ch).to_csv(TRACK_DIR / f"{tr_name}_feats.csv", index=False)

    name = set_name(args.split, args.time, args.pred)
    data = pickle.load(open(TRACK_DIR / f"{name}.pkl", "rb"))
    Xe, Me = candidate_table(data, load_hints(args.split, args.time, args.cnn, args.pred), df, anchors)
    ch = pick(Me, sel.predict(Xe[X.columns]))
    summary(name, data, ch, Me, df)
    out = pd.DataFrame({"clip_id": list(data)}).merge(features_for(data, ch), on="clip_id", how="left")
    out.to_csv(TRACK_DIR / f"{name}_feats.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "feats"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--time", default="gt", choices=["gt", "pred", "oof"])
    ap.add_argument("--pred", default="")
    ap.add_argument("--cnn", default="transformer_both_grid", help="CV run whose boxes guide the car selection")
    ap.add_argument("--source", default="", help="only real or synthetic clips")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    {"run": cmd_run, "feats": cmd_feats}[args.cmd](args)
