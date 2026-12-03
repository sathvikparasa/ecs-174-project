"""Train the 3D CNN (models3d.Net3D) from scratch on the JPEG frames.

  python train3d.py                                             # default: 4 stages 32,64,128,256, 1 block each
  python train3d.py --channels 32,64,128 --blocks 2,2,2         # 3 stages, 2 blocks each
  python train3d.py --kt 5 --stem_kt 5                          # wider temporal kernels
  python train3d.py --size 144,256 --bs 4                       # higher resolution, smaller batch
  python train3d.py --data real                                 # real / synthetic / both
  python train3d.py --name NAME --eval_only --test              # test predictions, once, at the end

Uses the same splits (work/index.csv: train / val grouped by source video / test), losses,
metrics and selection score as train.py, so the numbers are directly comparable:
score = mean(type macro-F1, time within 1 s, box mIoU) on val.

Saves models/<name>.pt and results/<name>_log.json, _{val,test}_pred.csv, _{val,test}_timeprob.npz.
The log stores the full architecture config; compare runs with `python compare.py`.
"""
import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.ops import generalized_box_iou_loss

from config import INDEX, MODELS, RESULTS
from dataset import ClipFrames, collate
from extract_features import pick_device
from models import time_loss
from models3d import Net3D
from train import PRED_COLS, get_splits, class_weights, evaluate, score


def ints(s):
    return tuple(int(v) for v in s.split(","))


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    rows, probs = [], {}
    for b in loader:
        f, m, t = b["frames"].to(device), b["mask"].to(device), b["times"].to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            out = model(f, m, t)
            p = out["time_prob"]
            idx = p.argmax(1)
            box_pred = model.box_at(out, idx).float().cpu().numpy()
            box_gt_time = model.box_at(out, b["time_idx"].to(device)).float().cpu().numpy()
        cls = out["type_logits"].float().softmax(1).cpu().numpy()
        p, idx, t, m = p.float().cpu().numpy(), idx.cpu().numpy(), t.cpu().numpy(), m.cpu().numpy()
        for i, cid in enumerate(b["clip_id"]):
            n = m[i].sum()
            rows.append([cid, int(cls[i].argmax()), float(t[i, idx[i]]), float(p[i, idx[i]]),
                         *box_pred[i], *box_gt_time[i], *cls[i]])
            probs[cid] = np.stack([t[i, :n], p[i, :n]]).astype(np.float32)
    return pd.DataFrame(rows, columns=PRED_COLS), probs


def main():
    ap = argparse.ArgumentParser()
    # architecture
    ap.add_argument("--channels", type=ints, default=(32, 64, 128, 256), help="channels per stage")
    ap.add_argument("--blocks", type=ints, default=(1, 1, 1, 1), help="residual blocks per stage")
    ap.add_argument("--kt", type=int, default=3, help="temporal kernel of the residual blocks (odd)")
    ap.add_argument("--stem_kt", type=int, default=3, help="temporal kernel of the stem (odd)")
    ap.add_argument("--size", type=ints, default=(112, 200), help="input H,W (frames are 180x320)")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--drop", type=float, default=0.3)
    # data
    ap.add_argument("--data", default="both", choices=["real", "synthetic", "both"])
    ap.add_argument("--num_frames", type=int, default=48, help="training window (frames at 4 fps); eval uses whole clips")
    ap.add_argument("--no_flip", action="store_true", help="turn off horizontal-flip augmentation")
    # optimisation
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--w_time", type=float, default=1.0)
    ap.add_argument("--w_box", type=float, default=5.0)
    ap.add_argument("--w_giou", type=float, default=1.0)
    ap.add_argument("--no_amp", action="store_true", help="train in fp32 instead of mixed precision")
    # run
    ap.add_argument("--test", action="store_true", help="also predict on test")
    ap.add_argument("--eval_only", action="store_true", help="load models/<name>.pt instead of training")
    ap.add_argument("--name", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    args.folds, args.fold = 0, 0  # get_splits() expects these; CV is not wired up for the 3D CNN

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    name = args.name or (f"c3d_c{'-'.join(map(str, args.channels))}_b{'-'.join(map(str, args.blocks))}"
                         f"_kt{args.kt}_{args.size[0]}x{args.size[1]}_{args.data}_s{args.seed}")
    device = pick_device(args.device)
    amp = device.type == "cuda" and not args.no_amp

    df = pd.read_csv(INDEX)
    tr, va, _ = get_splits(df, args)
    assert not set(tr.clip_id) & set(va.clip_id), "train/val overlap"
    real_tr = tr[tr.source == "real"]
    assert not set(real_tr.group) & set(va.group), "train/val share a source video"

    def loader(d, train=False):
        ds = ClipFrames(d, train=train, num_frames=args.num_frames if train else None, flip=not args.no_flip)
        if train:
            return DataLoader(ds, args.bs, shuffle=True, collate_fn=collate, num_workers=args.workers,
                              persistent_workers=args.workers > 0, drop_last=True, pin_memory=True)
        return DataLoader(ds, 1, collate_fn=collate, num_workers=min(args.workers, 2))  # whole clips, one at a time

    tr_dl, va_dl = loader(tr, train=True), loader(va)

    model = Net3D(args.channels, args.blocks, args.kt, args.stem_kt, args.size, args.d, args.drop).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{name}: {len(tr)} train ({len(real_tr)} real), {len(va)} val, device {device}, amp {amp}, "
          f"{n_params / 1e6:.2f}M params")

    cw = class_weights(tr.label).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(tr_dl), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=amp)

    ckpt, log_path = MODELS / f"{name}.pt", RESULTS / f"{name}_log.json"
    log, best = [], -1
    if args.eval_only:
        old = json.load(open(log_path))
        log = old["history"]

    for ep in range(0 if args.eval_only else args.epochs):
        model.train()
        t0, tot = time.time(), np.zeros(4)
        for b in tr_dl:
            f = b["frames"].to(device, non_blocking=True)
            m, t = b["mask"].to(device), b["times"].to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                out = model(f, m, t)
                box = model.box_at(out, b["time_idx"].to(device))  # box at the true crash frame
            gt = b["box"].to(device)
            l_type = F.cross_entropy(out["type_logits"].float(), b["label"].to(device), weight=cw)
            l_time = time_loss(out["time_logits"], b["time_soft"].to(device), m)
            l_box = args.w_box * F.l1_loss(box, gt) + args.w_giou * generalized_box_iou_loss(box, gt, reduction="mean")
            loss = l_type + args.w_time * l_time + l_box

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += [loss.item(), l_type.item(), l_time.item(), l_box.item()]
        tot /= len(tr_dl)

        pred, _ = predict(model, va_dl, device, amp)
        mt = evaluate(pred, df)
        s = score(mt)
        log.append(dict(epoch=ep, loss=tot[0], l_type=tot[1], l_time=tot[2], l_box=tot[3], val_score=s,
                        **{k: v for k, v in mt.items() if k != "confusion"}))
        saved = ""
        if s > best:
            best, saved = s, " (saved)"
            torch.save(dict(state=model.state_dict(), args=vars(args), epoch=ep), ckpt)
        mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0
        print(f"ep {ep:2d}  loss {tot[0]:.3f} (type {tot[1]:.3f} time {tot[2]:.3f} box {tot[3]:.3f})  "
              f"val F1 {mt['macro_f1']:.3f} acc {mt['acc']:.3f} t<1s {mt['time_within_1s']:.3f} "
              f"mIoU {mt['box_miou']:.3f}  score {s:.3f}  {time.time() - t0:.0f}s  {mem:.1f}GB{saved}", flush=True)

    model.load_state_dict(torch.load(ckpt, map_location=device)["state"])
    sets = {"val": va}
    if args.test:
        sets["test"] = df[df.split == "test"]
    final = {}
    for split, d in sets.items():
        pred, probs = predict(model, loader(d), device, amp)
        pred.to_csv(RESULTS / f"{name}_{split}_pred.csv", index=False)
        np.savez_compressed(RESULTS / f"{name}_{split}_timeprob.npz", **probs)
        final[split] = evaluate(pred, df)

    if args.eval_only:
        old["final"].update(final)
        json.dump(old, open(log_path, "w"), indent=1)
        final = old["final"]
    else:
        best_ep = max(log, key=lambda r: r["val_score"])["epoch"]
        json.dump(dict(args=vars(args), params=n_params, best_epoch=best_ep, history=log, final=final),
                  open(log_path, "w"), indent=1)
    for split, mt in final.items():
        stats = "  ".join(f"{k} {v:.3f}" for k, v in mt.items() if k not in ("confusion", "n"))
        print(f"[{name}] {split}: {stats}  (n={mt['n']})")


if __name__ == "__main__":
    main()
