"""PyTorch Dataset over the extracted frames + labels (no model inside).

Each item is one clip window:
  frames    (T, 3, H, W) float tensor in [0, 1]   (ImageNet-normalize in your model if needed)
  times     (T,)  timestamp of each frame in seconds (true decoded timestamps, VFR-safe)
  time_idx  int   index of the frame closest to the accident
  time_soft (T,)  Gaussian soft target around the accident time (sums to 1)
  label     int   accident type, index into config.CLASSES
  box       (4,)  accident box x1, y1, x2, y2 normalized to [0, 1]
  synthetic int   1 for CARLA clips, 0 for real

Usage:
  df = pd.read_csv(INDEX); ds = ClipFrames(df[df.split == "train"], train=True, num_frames=16)
  loader = DataLoader(ds, batch_size=8, collate_fn=collate, shuffle=True)
"""
import random

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import FRAMES

TIME_SIGMA = 0.5  # seconds


class ClipFrames(Dataset):
    """num_frames=None returns every stored frame (4 fps, variable length -> use collate).
    num_frames=N returns a fixed-length window of N consecutive frames; in training the window
    is placed randomly but always contains the accident."""

    def __init__(self, df: pd.DataFrame, train=False, num_frames=None, flip=True):
        self.df = df.reset_index(drop=True)
        self.train, self.num_frames, self.flip = train, num_frames, flip
        self.times = {c: np.load(FRAMES / c / "meta.npz")["times"] for c in self.df.clip_id}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        times = self.times[r.clip_id]
        T = len(times)
        acc = int(np.argmin(np.abs(times - r.accident_time)))
        s, e = 0, T
        if self.num_frames and T > self.num_frames:
            L = self.num_frames
            if self.train:
                lo, hi = max(0, acc - L + 2), min(acc - 1, T - L)
                s = random.randint(lo, hi) if hi >= lo else max(0, min(acc - L // 2, T - L))
            else:  # centred on the middle of the clip: no label leakage at eval time
                s = (T - L) // 2
            e = s + L
        imgs = np.stack([cv2.imread(str(FRAMES / r.clip_id / f"{k:05d}.jpg"))[:, :, ::-1] for k in range(s, e)])
        box = np.array([r.x1, r.y1, r.x2, r.y2], np.float32)
        if self.train and self.flip and random.random() < 0.5:
            imgs = imgs[:, :, ::-1]
            box = np.array([1 - box[2], box[1], 1 - box[0], box[3]], np.float32)
        t = times[s:e].astype(np.float32)
        q = np.exp(-0.5 * ((t - r.accident_time) / TIME_SIGMA) ** 2)
        q = q / q.sum() if q.sum() > 1e-6 else np.zeros_like(t)  # all-zero: accident outside window
        return dict(
            frames=torch.from_numpy(np.ascontiguousarray(imgs)).permute(0, 3, 1, 2).float() / 255,
            times=torch.from_numpy(t), time_idx=acc - s, time_soft=torch.from_numpy(q.astype(np.float32)),
            label=int(r.label), box=torch.from_numpy(box), accident_time=float(r.accident_time),
            synthetic=int(r.source == "synthetic"), clip_id=r.clip_id,
        )


def collate(batch):
    """Pads variable-length clips; returns mask (B, T) marking real frames."""
    B, T = len(batch), max(len(b["times"]) for b in batch)
    _, C, H, W = batch[0]["frames"].shape
    out = dict(frames=torch.zeros(B, T, C, H, W), mask=torch.zeros(B, T, dtype=torch.bool),
               times=torch.zeros(B, T), time_soft=torch.zeros(B, T))
    for i, b in enumerate(batch):
        n = len(b["times"])
        out["frames"][i, :n], out["mask"][i, :n] = b["frames"], True
        out["times"][i, :n], out["time_soft"][i, :n] = b["times"], b["time_soft"]
    for k in ("time_idx", "label", "synthetic"):
        out[k] = torch.tensor([b[k] for b in batch])
    out["accident_time"] = torch.tensor([b["accident_time"] for b in batch])
    out["box"] = torch.stack([b["box"] for b in batch])
    out["clip_id"] = [b["clip_id"] for b in batch]
    return out
