"""Val clips padded to ~30 s with normal-driving frames from other val clips, to mimic the long test clips
without looking at test. Scores the 5-fold ensemble of each CV run.

  python long_val.py transformer_both_grid r3_dino_tf r3_dino_tf_stitch
"""
import argparse
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import INDEX, MODELS, BACKBONES
from dataset import ClipFeatures, collate, labels, row_box
from extract_features import pick_device
from metrics import summarize
from models import Net


class LongVal(ClipFeatures):
    def __init__(self, df, target=120, seed=0, **kw):
        super().__init__(df, **kw)
        self.target, self.seed = target, seed

    def __getitem__(self, i):
        random.seed(self.seed * 10000 + i)  # same padding for every model
        r = self.df.iloc[i]
        t = self.times[r.clip_id]
        f = np.asarray(self.load(r.clip_id))
        k = int(np.argmin(np.abs(t - r.accident_time)))
        acc_t = r.accident_time
        self.num_frames = self.target
        for _ in range(10):
            if len(t) >= self.target - 8:
                break
            f, t, k, acc_t = self.add_distractor(f, t, k, acc_t)
        f = torch.from_numpy(np.array(f, dtype=np.float32))
        if self.pool == "global":
            f = f.mean((2, 3), keepdim=True)
        item = labels(r, t, k, row_box(r), acc_t)
        item["feats"] = f
        return item


@torch.no_grad()
def run(name, va, device, type_from=None):
    """name can be "a+b" to average the fold models of several runs; type_from takes the crash type from one run."""
    probs, curves = 0, None
    n_type = 5 if type_from else len(name.split("+")) * 5
    runs = [(n, k) for n in name.split("+") for k in range(5)]
    for n, k in runs:
        ck = torch.load(MODELS / f"{n}_f{k}.pt", map_location=device)
        a = ck["args"]
        feats = a.get("feats", "resnet18")
        model = Net(a["model"], cells=15 if a["pool"] == "grid" else 1, d=a["d"], drop=a["drop"],
                    in_dim=BACKBONES[feats][1]).to(device).eval()
        model.load_state_dict(ck["state"])
        dl = DataLoader(LongVal(va, pool=a["pool"], feats=feats), 8, collate_fn=collate)
        P, C, meta = [], [], []
        for b in dl:
            out = model(b["feats"].to(device), b["mask"].to(device), b["times"].to(device))
            P.append(out["type_logits"].softmax(1).cpu())
            C += [p[:m.sum()].numpy() for p, m in zip(out["time_prob"].cpu(), b["mask"])]
            meta += [(t[:m.sum()].numpy(), at, l) for t, m, at, l in zip(b["times"], b["mask"], b["accident_time"], b["label"])]
        if type_from in (None, n):
            probs = probs + torch.cat(P).numpy() / n_type
        C = [c / len(runs) for c in C]
        curves = C if curves is None else [c0 + c for c0, c in zip(curves, C)]
    d = pd.DataFrame(dict(label=[m[2].item() for m in meta], pred_label=probs.argmax(1),
                          accident_time=[float(m[1]) for m in meta],
                          pred_time=[m[0][c.argmax()] for m, c in zip(meta, curves)]))
    for c in ("px1", "py1", "px2", "py2", "x1", "y1", "x2", "y2", "center_x", "center_y"):
        d[c] = 0.0  # boxes aren't scored here
    return summarize(d), np.mean([len(m[0]) for m in meta]) / 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--type_from", default=None)
    args = ap.parse_args()
    df = pd.read_csv(INDEX)
    va = df[df.split == "val"]
    device = pick_device()
    for name in args.names:
        m, secs = run(name, va, device, args.type_from)
        print(f"{name:40s} mean length {secs:4.1f} s  acc {m['acc']:.3f}  F1 {m['macro_f1']:.3f}  "
              f"t<1s {m['time_within_1s']:.3f}  t<2s {m['time_within_2s']:.3f}  median {m['time_median']:.2f}  "
              f"MAE {m['time_mae']:.2f}")


if __name__ == "__main__":
    main()
