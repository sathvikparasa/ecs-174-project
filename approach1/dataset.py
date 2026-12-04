"""Datasets for the extracted clips.

ClipFrames loads the JPEG frames, ClipFeatures loads the backbone features from extract_features.py.
Both return the same labels for each clip:
  times      timestamp of each frame (s)
  time_idx   index of the frame closest to the accident
  time_soft  Gaussian around the accident time, used as the time target
  label      accident type (index into config.CLASSES)
  box        accident box x1, y1, x2, y2 in [0, 1]

  ds = ClipFeatures(df[df.split == "train"], train=True, num_frames=160)
  loader = DataLoader(ds, batch_size=16, collate_fn=collate, shuffle=True)
"""
import random

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import FRAMES, BACKBONES

TIME_SIGMA = 0.5  # seconds


class ClipFrames(Dataset):
    def __init__(self, df: pd.DataFrame, train=False, num_frames=None, flip=True):
        self.df = df.reset_index(drop=True)
        self.train, self.num_frames, self.flip = train, num_frames, flip
        self.times = {c: np.load(FRAMES / c / "meta.npz")["times"] for c in self.df.clip_id}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        times = self.times[r.clip_id]
        acc = nearest_idx(times, r.accident_time)
        s, e = window(len(times), acc, self.num_frames, self.train)
        imgs = np.stack([cv2.imread(str(FRAMES / r.clip_id / f"{k:05d}.jpg"))[:, :, ::-1] for k in range(s, e)])
        box = row_box(r)
        if self.train and self.flip and random.random() < 0.5:
            imgs = imgs[:, :, ::-1]
            box = flip_box(box)
        item = labels(r, times[s:e], acc - s, box)
        item["frames"] = torch.from_numpy(np.ascontiguousarray(imgs)).permute(0, 3, 1, 2).float() / 255
        return item


class ClipFeatures(Dataset):
    # pool="global" averages the 3x5 grid down to one vector (pooling ablation).
    # stitch=p: in training, with probability p, glue pre-crash frames from another clip before or after
    # this one, so the model also practises on long clips with lots of normal driving (like the test set).
    def __init__(self, df: pd.DataFrame, train=False, num_frames=None, flip=False, pool="grid", feats="resnet18",
                 stitch=0.0):
        self.df = df.reset_index(drop=True)
        self.train, self.num_frames, self.pool, self.stitch = train, num_frames, pool, stitch
        self.dir = BACKBONES[feats][0]
        self.times = {c: np.load(FRAMES / c / "meta.npz")["times"] for c in self.df.clip_id}
        self.has_flip = {c: (self.dir / f"{c}_flip.npy").exists() for c in self.df.clip_id} if flip else {}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        times = self.times[r.clip_id]
        acc = nearest_idx(times, r.accident_time)
        s, e = window(len(times), acc, self.num_frames, self.train)
        name, box = r.clip_id, row_box(r)
        if self.train and self.has_flip.get(r.clip_id) and random.random() < 0.5:
            name, box = f"{r.clip_id}_flip", flip_box(box)
        f = self.load(name)
        assert len(f) == len(times), f"{name}: {len(f)} features but {len(times)} timestamps"
        f, t, k, acc_t = f[s:e], times[s:e], acc - s, r.accident_time
        if self.train and random.random() < self.stitch:
            f, t, k, acc_t = self.add_distractor(f, t, k, acc_t)
        f = torch.from_numpy(np.array(f, dtype=np.float32))
        if self.pool == "global":
            f = f.mean((2, 3), keepdim=True)
        item = labels(r, t, k, box, acc_t)
        item["feats"] = f
        return item

    def load(self, name):
        return np.load(self.dir / f"{name}.npy", mmap_mode="r")

    def add_distractor(self, f, t, k, acc_t, gap=0.25):
        room = (self.num_frames or 160) - len(t)
        o = self.df.iloc[random.randrange(len(self.df))]
        ot = self.times[o.clip_id]
        pre = np.flatnonzero(ot < o.accident_time - 2.0)  # well before the other clip's crash
        if room < 4 or len(pre) < 4:
            return f, t, k, acc_t
        L = random.randint(4, min(room, len(pre)))
        a = random.randint(0, len(pre) - L)
        of = np.asarray(self.load(o.clip_id)[pre[a]:pre[a] + L])
        ot = ot[pre[a]:pre[a] + L] - ot[pre[a]]
        if random.random() < 0.5:  # before
            shift = ot[-1] + gap - t[0]
            return np.concatenate([of, f]), np.concatenate([ot, t + shift]), k + L, acc_t + shift
        return np.concatenate([f, of]), np.concatenate([t, ot + t[-1] + gap]), k, acc_t


def nearest_idx(times, t):
    return int(np.argmin(np.abs(times - t)))


def window(T, acc, num_frames, train):

    if not num_frames or T <= num_frames:
        return 0, T
    L = num_frames
    if train:
        lo, hi = max(0, acc - L + 2), min(acc - 1, T - L)
        s = random.randint(lo, hi) if hi >= lo else max(0, min(acc - L // 2, T - L))
    else:
        s = (T - L) // 2
    return s, s + L


def row_box(r):
    return np.array([r.x1, r.y1, r.x2, r.y2], np.float32)


def flip_box(box):
    return np.array([1 - box[2], box[1], 1 - box[0], box[3]], np.float32)


def soft_time_target(t, accident_time, sigma=TIME_SIGMA):
    q = np.exp(-0.5 * ((t - accident_time) / sigma) ** 2)
    if q.sum() < 1e-6:  # accident isn't in this window
        return np.zeros_like(t, dtype=np.float32)
    return (q / q.sum()).astype(np.float32)


def labels(r, t, time_idx, box, accident_time=None):
    acc_t = r.accident_time if accident_time is None else accident_time
    t = t.astype(np.float32)
    return dict(times=torch.from_numpy(t), time_idx=time_idx,
                time_soft=torch.from_numpy(soft_time_target(t, acc_t)),
                label=int(r.label), box=torch.from_numpy(box), accident_time=float(acc_t),
                clip_id=r.clip_id)


def collate(batch):
    """Pad clips to the same length. mask (B, T) is True for real frames."""
    B, T = len(batch), max(len(b["times"]) for b in batch)
    out = dict(mask=torch.zeros(B, T, dtype=torch.bool), times=torch.zeros(B, T), time_soft=torch.zeros(B, T))
    key = "feats" if "feats" in batch[0] else "frames"
    out[key] = torch.zeros(B, T, *batch[0][key].shape[1:])
    for i, b in enumerate(batch):
        n = len(b["times"])
        out["mask"][i, :n] = True
        out["times"][i, :n] = b["times"]
        out["time_soft"][i, :n] = b["time_soft"]
        out[key][i, :n] = b[key]
    out["time_idx"] = torch.tensor([b["time_idx"] for b in batch])
    out["label"] = torch.tensor([b["label"] for b in batch])
    out["accident_time"] = torch.tensor([b["accident_time"] for b in batch])
    out["box"] = torch.stack([b["box"] for b in batch])
    out["clip_id"] = [b["clip_id"] for b in batch]
    return out
