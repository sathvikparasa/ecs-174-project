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


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_backbone(device):
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    body = torch.nn.Sequential(*list(m.children())[:-2]).eval()  # drop avgpool + fc
    return body.to(device)


def load_clip(clip_dir):
    files = sorted(clip_dir.glob("*.jpg"))
    imgs = [cv2.imread(str(f))[:, :, ::-1] for f in files]
    return np.stack(imgs)


@torch.no_grad()
def embed(body, imgs, device, bs=64):
    mean, std = MEAN.to(device), STD.to(device)
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + bs])).to(device).permute(0, 3, 1, 2).float() / 255
        x = (x - mean) / std
        f = body(x)
        f = F.adaptive_avg_pool2d(f, FEAT_GRID)
        out.append(f.half().cpu().numpy())
    return np.concatenate(out)


def save_atomic(path, arr):
    # reruns skip existing files, so don't leave a half-written one if we crash
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, arr)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument("--bs", type=int, default=64)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    print(f"device: {device}")
    body = build_backbone(device)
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
        save_atomic(out, embed(body, imgs, device, args.bs))
        if args.flip:
            save_atomic(out_f, embed(body, imgs[:, :, ::-1], device, args.bs))


if __name__ == "__main__":
    main()
