"""Train a model that predicts crash type, crash time and the crash box from backbone features.

  python train.py --model transformer
  python train.py --model transformer --data real          # real / synthetic / both
  python train.py --model transformer --pool global        # no spatial grid
  python train.py --model transformer --feats dinov2       # DINOv2 features instead of ResNet-18
  python train.py --model transformer --flip               # needs extract_features.py --flip
  python train.py --model transformer --folds 5 --fold 0   # cross-validation on real train
  python train.py --name transformer_both_grid_s1 --model transformer --eval_only --test

The best epoch is picked on val with score = mean(type macro-F1, time within 1 s, box mIoU).
Saves models/<name>.pt and results/<name>_log.json, _{val,test}_pred.csv, _{val,test}_timeprob.npz.
CV runs also save results/<name>_f<k>_oof.csv, which yolo_boxes.py uses.
"""
import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from torchvision.ops import generalized_box_iou_loss

from config import INDEX, MODELS, RESULTS, CLASSES, BACKBONES
from dataset import ClipFeatures, collate
from extract_features import pick_device
from metrics import summarize
from models import Net, time_loss

PRED_COLS = ["clip_id", "pred_label", "pred_time", "time_conf", "px1", "py1", "px2", "py2",
             "gx1", "gy1", "gx2", "gy2"] + [f"p_{c}" for c in CLASSES]


def score(m):
    return (m["macro_f1"] + m["time_within_1s"] + m["box_miou"]) / 3


def get_splits(df, args):
    real = df[(df.split == "train") & (df.source == "real")]
    syn = df[(df.split == "train") & (df.source == "synthetic")]
    fold = None
    if args.folds:
        # grouped by source video so a video never ends up on both sides
        skf = StratifiedGroupKFold(args.folds, shuffle=True, random_state=0)
        tr_i, ho_i = list(skf.split(real, real.label, real.group))[args.fold]
        real, fold = real.iloc[tr_i], real.iloc[ho_i]
    train = {"real": real, "synthetic": syn, "both": pd.concat([real, syn])}[args.data]
    return train, df[df.split == "val"], fold


def class_weights(labels):
    n = np.bincount(labels, minlength=len(CLASSES)).astype(float)
    w = n.sum() / (len(CLASSES) * np.maximum(n, 1))
    return torch.tensor(w / (w * n).sum() * n.sum(), dtype=torch.float32)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    rows, probs = [], {}
    for b in loader:
        f, m, t = b["feats"].to(device), b["mask"].to(device), b["times"].to(device)
        out = model(f, m, t)
        p = out["time_prob"]
        idx = p.argmax(1)
        box_pred = model.box_at(out, idx).cpu().numpy()
        box_gt_time = model.box_at(out, b["time_idx"].to(device)).cpu().numpy()
        cls = out["type_logits"].softmax(1).cpu().numpy()
        p, idx, t, m = p.cpu().numpy(), idx.cpu().numpy(), t.cpu().numpy(), m.cpu().numpy()
        for i, cid in enumerate(b["clip_id"]):
            n = m[i].sum()
            rows.append([cid, int(cls[i].argmax()), float(t[i, idx[i]]), float(p[i, idx[i]]),
                         *box_pred[i], *box_gt_time[i], *cls[i]])
            probs[cid] = np.stack([t[i, :n], p[i, :n]]).astype(np.float32)
    return pd.DataFrame(rows, columns=PRED_COLS), probs


def evaluate(pred, df):
    d = pred.merge(df, on="clip_id")
    m = summarize(d)
    m["box_miou_at_gt_time"] = summarize(d, box_cols=("gx1", "gy1", "gx2", "gy2"))["box_miou"]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tcn", choices=["mlp", "tcn", "gru", "transformer"])
    ap.add_argument("--data", default="both", choices=["real", "synthetic", "both"])
    ap.add_argument("--pool", default="grid", choices=["grid", "global"])
    ap.add_argument("--feats", default="resnet18", choices=list(BACKBONES))
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--stitch", type=float, default=0.0, help="chance of padding a training clip with distractor frames")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--drop", type=float, default=0.3)
    ap.add_argument("--num_frames", type=int, default=160, help="training window length; eval uses whole clips")
    ap.add_argument("--w_time", type=float, default=1.0)
    ap.add_argument("--w_box", type=float, default=5.0)
    ap.add_argument("--w_giou", type=float, default=1.0)
    ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--test", action="store_true", help="also predict on test")
    ap.add_argument("--eval_only", action="store_true", help="load models/<name>.pt instead of training")
    ap.add_argument("--name", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    base = args.name or f"{args.model}_{args.data}_{args.pool}{'_flip' if args.flip else ''}"
    name = f"{base}_f{args.fold}" if args.folds else base
    device = pick_device(args.device)

    df = pd.read_csv(INDEX)
    tr, va, fold = get_splits(df, args)
    print(f"{name}: {len(tr)} train ({(tr.source == 'real').sum()} real), {len(va)} val, device {device}")

    def loader(d, train=False):
        ds = ClipFeatures(d, train=train, num_frames=args.num_frames if train else None,
                          flip=args.flip and train, pool=args.pool, feats=args.feats,
                          stitch=args.stitch if train else 0.0)
        if train:
            return DataLoader(ds, args.bs, shuffle=True, collate_fn=collate, num_workers=args.workers,
                              persistent_workers=args.workers > 0, drop_last=True)
        return DataLoader(ds, 8, collate_fn=collate, num_workers=args.workers)

    tr_dl, va_dl = loader(tr, train=True), loader(va)

    model = Net(args.model, cells=15 if args.pool == "grid" else 1, d=args.d, drop=args.drop,
                in_dim=BACKBONES[args.feats][1]).to(device)
    cw = class_weights(tr.label).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(tr_dl), pct_start=0.1)

    ckpt, log_path = MODELS / f"{name}.pt", RESULTS / f"{name}_log.json"
    log, best = [], -1
    if args.eval_only:
        old = json.load(open(log_path))
        log = old["history"]

    for ep in range(0 if args.eval_only else args.epochs):
        model.train()
        t0, tot = time.time(), np.zeros(4)
        for b in tr_dl:
            f, m, t = b["feats"].to(device), b["mask"].to(device), b["times"].to(device)
            out = model(f, m, t)
            l_type = F.cross_entropy(out["type_logits"], b["label"].to(device), weight=cw)
            l_time = time_loss(out["time_logits"], b["time_soft"].to(device), m)
            box, gt = model.box_at(out, b["time_idx"].to(device)), b["box"].to(device)  # box at the true crash frame
            l_box = args.w_box * F.l1_loss(box, gt) + args.w_giou * generalized_box_iou_loss(box, gt, reduction="mean")
            loss = l_type + args.w_time * l_time + l_box

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += [loss.item(), l_type.item(), l_time.item(), l_box.item()]
        tot /= len(tr_dl)

        pred, _ = predict(model, va_dl, device)
        m = evaluate(pred, df)
        s = score(m)
        log.append(dict(epoch=ep, loss=tot[0], l_type=tot[1], l_time=tot[2], l_box=tot[3], val_score=s,
                        **{k: v for k, v in m.items() if k != "confusion"}))
        saved = ""
        if s > best:
            best, saved = s, " (saved)"
            torch.save(dict(state=model.state_dict(), args=vars(args), epoch=ep), ckpt)
        print(f"ep {ep:2d}  loss {tot[0]:.3f} (type {tot[1]:.3f} time {tot[2]:.3f} box {tot[3]:.3f})  "
              f"val F1 {m['macro_f1']:.3f} acc {m['acc']:.3f} t<1s {m['time_within_1s']:.3f} "
              f"mIoU {m['box_miou']:.3f}  score {s:.3f}  {time.time() - t0:.0f}s{saved}", flush=True)

    model.load_state_dict(torch.load(ckpt, map_location=device)["state"])
    sets = {"val": va}
    if args.test:
        sets["test"] = df[df.split == "test"]
    final = {}
    for split, d in sets.items():
        pred, probs = predict(model, loader(d), device)
        pred.to_csv(RESULTS / f"{name}_{split}_pred.csv", index=False)
        np.savez_compressed(RESULTS / f"{name}_{split}_timeprob.npz", **probs)
        final[split] = evaluate(pred, df)
    if fold is not None:
        pred, _ = predict(model, loader(fold), device)
        pred.to_csv(RESULTS / f"{base}_f{args.fold}_oof.csv", index=False)
        final["oof"] = evaluate(pred, df)

    if args.eval_only:
        old["final"].update(final)
        final = old["final"]
        json.dump(old, open(log_path, "w"), indent=1)
    else:
        best_ep = max(log, key=lambda r: r["val_score"])["epoch"]
        json.dump(dict(args=vars(args), best_epoch=best_ep, history=log, final=final), open(log_path, "w"), indent=1)
    for split, m in final.items():
        stats = "  ".join(f"{k} {v:.3f}" for k, v in m.items() if k not in ("confusion", "n"))
        print(f"[{name}] {split}: {stats}  (n={m['n']})")


if __name__ == "__main__":
    main()
