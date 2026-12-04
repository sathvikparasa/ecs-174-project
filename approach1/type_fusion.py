"""Crash type from vehicle motion (tracks.py), on its own and combined with the CNN's class probabilities.

Trained on real train (+ synthetic) with a gradient-boosted classifier. The CNN probabilities for real train
come from cross-validation (out-of-fold), so the classifier never sees a CNN prediction on its own training clip.

  python type_fusion.py --cnn transformer_both_grid --time gt     # motion at the true crash time (upper bound)
  python type_fusion.py --cnn transformer_both_grid --time pred --pred transformer_both_grid_s1
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

from config import INDEX, RESULTS, CLASSES
from tracks import TRACK_DIR, set_name

P_COLS = [f"p_{c}" for c in CLASSES] + ["time_conf"]  # how sure the CNN is about the crash time
NOT_FEATS = {"clip_id", "ux1", "uy1", "ux2", "uy2", "sel_t"}


def cnn_probs(name, split):
    """Out-of-fold probabilities for real train; the mean of the 5 fold models for val/test."""
    if split == "train":
        return pd.concat([pd.read_csv(f) for f in sorted(RESULTS.glob(f"{name}_f*_oof.csv"))])[["clip_id", *P_COLS]]
    preds = [pd.read_csv(RESULTS / f"{name}_f{k}_{split}_pred.csv").set_index("clip_id")[P_COLS] for k in range(5)]
    return (sum(preds) / len(preds)).reset_index()


def fit(X, y, w, seed=0):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                       min_samples_leaf=20, random_state=seed)
    return m.fit(X, y, sample_weight=w)


def balanced(y):
    n = np.bincount(y, minlength=len(CLASSES))
    return (len(y) / (len(CLASSES) * np.maximum(n, 1)))[y]


def report(name, y, p):
    pred = p.argmax(1)
    f1s = f1_score(y, pred, average=None, labels=range(len(CLASSES)), zero_division=0)
    print(f"  {name:22s} acc {accuracy_score(y, pred):.3f}  macro-F1 {f1_score(y, pred, average='macro'):.3f}  "
          + " ".join(f"{c} {v:.2f}" for c, v in zip(CLASSES, f1s)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn", required=True, help="CV run name of the CNN (needs <name>_f*_oof.csv)")
    ap.add_argument("--time", default="gt", choices=["gt", "pred"])
    ap.add_argument("--pred", default="")
    ap.add_argument("--split", default="val")
    ap.add_argument("--syn", action="store_true", help="add synthetic clips (motion at their true crash time)")
    args = ap.parse_args()

    df = pd.read_csv(INDEX)
    tr_m = pd.read_csv(TRACK_DIR / f"{set_name('train', 'gt' if args.time == 'gt' else 'oof', args.cnn)}_feats.csv")
    if args.syn and args.time != "gt":
        tr_m = pd.concat([tr_m, pd.read_csv(TRACK_DIR / "train_gt_feats.csv")]).drop_duplicates("clip_id")
    ev_m = pd.read_csv(TRACK_DIR / f"{set_name(args.split, args.time, args.pred)}_feats.csv")
    feats = [c for c in tr_m.columns if c not in NOT_FEATS]

    tr = tr_m.merge(df[["clip_id", "label", "source", "group"]], on="clip_id")
    tr = tr.merge(cnn_probs(args.cnn, "train"), on="clip_id", how="left")  # synthetic: no CNN probs (NaN)
    if not args.syn:
        tr = tr[tr.source == "real"]
    ev = ev_m.merge(df[["clip_id", "label"]], on="clip_id").merge(cnn_probs(args.cnn, args.split), on="clip_id")
    real = tr[tr.source == "real"]
    print(f"train {len(tr)} clips ({len(real)} real), {args.split} {len(ev)} clips, {len(feats)} motion features")

    # CV on real train: grouped by video, synthetic always in training
    oof = {k: np.zeros((len(real), len(CLASSES))) for k in ("motion", "fused")}
    skf = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    syn = tr[tr.source == "synthetic"]
    for tr_i, ho_i in skf.split(real, real.label, real.group):
        fit_rows = pd.concat([real.iloc[tr_i], syn])
        for k, cols in (("motion", feats), ("fused", feats + P_COLS)):
            m = fit(fit_rows[cols], fit_rows.label, balanced(fit_rows.label.values))
            oof[k][ho_i] = m.predict_proba(real.iloc[ho_i][cols])
    print(f"real train, out-of-fold (n={len(real)}):")
    report("CNN only", real.label.values, real[P_COLS[:-1]].values)
    report("motion only", real.label.values, oof["motion"])
    report("CNN + motion", real.label.values, oof["fused"])

    print(f"{args.split}, motion at {args.time} time (n={len(ev)}):")
    report("CNN only (5-fold mean)", ev.label.values, ev[P_COLS[:-1]].values)
    for k, cols in (("motion only", feats), ("CNN + motion", feats + P_COLS)):
        p = np.mean([fit(tr[cols], tr.label, balanced(tr.label.values), s).predict_proba(ev[cols]) for s in range(3)], 0)
        report(k, ev.label.values, p)


if __name__ == "__main__":
    main()
