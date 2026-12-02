"""Compare CV runs: out-of-fold metrics on real train, and the 5 fold models averaged on val (or test).

  python cv_report.py transformer_both_grid r3_dino_tf r3_dino_tf_stitch
  python cv_report.py r3_dino_tf --split test --save      # writes results/<name>_ens_test_pred.csv
"""
import argparse

import numpy as np
import pandas as pd

from config import INDEX, RESULTS, CLASSES
from metrics import summarize

P_COLS = [f"p_{c}" for c in CLASSES]
BOX = ["px1", "py1", "px2", "py2"]
KEYS = ["acc", "macro_f1", "time_within_1s", "time_median", "time_mae", "box_miou", "box_miou_at_gt_time"]


def ensemble(name, split):
    """Average the 5 fold models: class probabilities, time curves (crash time = peak of the mean curve), boxes."""
    preds = [pd.read_csv(RESULTS / f"{name}_f{k}_{split}_pred.csv").set_index("clip_id") for k in range(5)]
    curves = [np.load(RESULTS / f"{name}_f{k}_{split}_timeprob.npz") for k in range(5)]
    out = preds[0].copy()
    num = [c for c in out.columns if c != "pred_label"]
    out[num] = sum(p[num] for p in preds) / 5
    out["pred_label"] = out[P_COLS].values.argmax(1)
    for cid in out.index:
        t, _ = curves[0][cid]
        p = sum(c[cid][1] for c in curves) / 5
        k = int(p.argmax())
        out.loc[cid, ["pred_time", "time_conf"]] = t[k], p[k]
        # box from the fold whose own crash time is closest to the ensemble's
        best = min(range(5), key=lambda i: abs(preds[i].loc[cid, "pred_time"] - t[k]))
        out.loc[cid, BOX] = preds[best].loc[cid, BOX].values
    return out.reset_index()


def metrics(pred, df):
    d = pred.merge(df, on="clip_id")
    m = summarize(d)
    m["box_miou_at_gt_time"] = summarize(d, box_cols=("gx1", "gy1", "gx2", "gy2"))["box_miou"]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--split", default="val")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    df = pd.read_csv(INDEX)
    rows = []
    for name in args.names:
        oof = pd.concat([pd.read_csv(f) for f in sorted(RESULTS.glob(f"{name}_f*_oof.csv"))])
        ens = ensemble(name, args.split)
        if args.save:
            ens.to_csv(RESULTS / f"{name}_ens_{args.split}_pred.csv", index=False)
        for where, pred in (("oof", oof), (f"{args.split} ens", ens)):
            m = metrics(pred, df)
            rows.append(dict(run=name, on=where, n=m["n"], **{k: m[k] for k in KEYS}))
    t = pd.DataFrame(rows)
    t["score"] = (t.macro_f1 + t.time_within_1s + t.box_miou) / 3
    print(t.sort_values(["on", "score"], ascending=[True, False]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
