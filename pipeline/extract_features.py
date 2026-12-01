"""Step 3: per-frame CNN features with an ImageNet-pretrained ResNet-18.

Each 180x320 frame -> layer4 map (512 x 6 x 10) -> avg-pooled to FEAT_GRID (3x5),
stored fp16 as features/<clip_id>.npy with shape (T, 512, 3, 5). Keeping a small
spatial grid (instead of one vector per frame) lets the head regress the
accident location.

With --flip, a horizontally-flipped copy is stored too (<clip_id>_flip.npy) for
augmentation (box x-coordinates are mirrored in the dataset).
"""
import argparse

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
from tqdm import tqdm

from config import FRAMES, FEATS, INDEX, FEAT_GRID

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_backbone():
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    body = torch.nn.Sequential(*list(m.children())[:-2]).eval()  # drop avgpool + fc
    return body


def load_clip(clip_dir):
    files = sorted(clip_dir.glob("*.jpg"))
    imgs = [cv2.imread(str(f))[:, :, ::-1] for f in files]
    return np.stack(imgs)


@torch.no_grad()
def embed(body, imgs, bs=64):
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + bs])).permute(0, 3, 1, 2).float() / 255
        x = (x - MEAN) / STD
        f = body(x)
        f = F.adaptive_avg_pool2d(f, FEAT_GRID)
        out.append(f.half().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    body = build_backbone()
    df = pd.read_csv(INDEX)
    ids = df.clip_id.tolist()[args.shard::args.nshards]
    for cid in tqdm(ids):
        out = FEATS / f"{cid}.npy"
        out_f = FEATS / f"{cid}_flip.npy"
        if out.exists() and (out_f.exists() or not args.flip):
            continue
        if not (FRAMES / cid / "meta.npz").exists():
            continue
        imgs = load_clip(FRAMES / cid)
        np.save(out, embed(body, imgs))
        if args.flip:
            np.save(out_f, embed(body, imgs[:, :, ::-1]))


if __name__ == "__main__":
    main()
