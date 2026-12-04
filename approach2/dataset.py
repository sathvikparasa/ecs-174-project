"""Datasets for the extracted clips.

ClipFrames loads the JPEG frames, ClipFeatures loads the ResNet-18 features from extract_features.py.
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

from config import FRAMES, FEATS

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
    # for the pooling ablation, pool="global" averages the 3x5 grid down to one vector
    def __init__(self, df: pd.DataFrame, train=False, num_frames=None, flip=False, pool="grid"):
        self.df = df.reset_index(drop=True)
        self.train, self.num_frames, self.pool = train, num_frames, pool
        self.times = {c: np.load(FRAMES / c / "meta.npz")["times"] for c in self.df.clip_id}
        self.has_flip = {c: (FEATS / f"{c}_flip.npy").exists() for c in self.df.clip_id} if flip else {}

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
        f = np.load(FEATS / f"{name}.npy", mmap_mode="r")
        assert len(f) == len(times), f"{name}: {len(f)} features but {len(times)} timestamps"
        f = torch.from_numpy(np.array(f[s:e], dtype=np.float32))
        if self.pool == "global":
            f = f.mean((2, 3), keepdim=True)
        item = labels(r, times[s:e], acc - s, box)
        item["feats"] = f
        return item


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


def labels(r, t, time_idx, box):
    t = t.astype(np.float32)
    return dict(times=torch.from_numpy(t), time_idx=time_idx,
                time_soft=torch.from_numpy(soft_time_target(t, r.accident_time)),
                label=int(r.label), box=torch.from_numpy(box), accident_time=float(r.accident_time),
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
