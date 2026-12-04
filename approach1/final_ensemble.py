"""Final model: crash type from one CV run's 5 fold models, crash time from the averaged time curves of
several runs, box from whichever fold model's own crash time is closest to the ensemble's.

  python final_ensemble.py --type r3_dino_tf_stitch1 --time r3_dino_tf_stitch1 r3_dino_gru_stitch --split val
  python final_ensemble.py ... --split test --save        # writes results/final_test_pred.csv and _timeprob.npz
"""
import argparse

import numpy as np
import pandas as pd

from config import INDEX, RESULTS
from cv_report import P_COLS, BOX, KEYS, metrics


def load(name, split):
    preds = [pd.read_csv(RESULTS / f"{name}_f{k}_{split}_pred.csv").set_index("clip_id") for k in range(5)]
    curves = [np.load(RESULTS / f"{name}_f{k}_{split}_timeprob.npz") for k in range(5)]
    return preds, curves


def combine(type_run, time_runs, split):
    type_preds, _ = load(type_run, split)
    preds, curves = [], []
    for r in time_runs:
        p, c = load(r, split)
        preds += p
        curves += c
    out = type_preds[0].copy()
    num = [c for c in out.columns if c != "pred_label"]
    out[num] = sum(p[num] for p in type_preds) / len(type_preds)
    out["pred_label"] = out[P_COLS].values.argmax(1)
    mean_curves = {}
    for cid in out.index:
        t, _ = curves[0][cid]
        p = sum(c[cid][1] for c in curves) / len(curves)
        mean_curves[cid] = np.stack([t, p])
        k = int(p.argmax())
        out.loc[cid, ["pred_time", "time_conf"]] = t[k], p[k]
        best = min(preds, key=lambda d: abs(d.loc[cid, "pred_time"] - t[k]))
        out.loc[cid, BOX] = best.loc[cid, BOX].values
    return out.reset_index(), mean_curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", required=True)
    ap.add_argument("--time", nargs="+", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    pred, curves = combine(args.type, args.time, args.split)
    if args.save:
        pred.to_csv(RESULTS / f"final_{args.split}_pred.csv", index=False)
        np.savez_compressed(RESULTS / f"final_{args.split}_timeprob.npz", **curves)
    m = metrics(pred, pd.read_csv(INDEX))
    print(f"{args.split} (n={m['n']}): " + "  ".join(f"{k} {m[k]:.3f}" for k in KEYS))


if __name__ == "__main__":
    main()
