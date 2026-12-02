"""Step 3: per-frame features from a frozen pretrained backbone.

  python extract_features.py                       # ResNet-18 (ImageNet) -> work/features/
  python extract_features.py --backbone dinov2     # DINOv2 ViT-B/14 -> work/features_dinov2/

Each frame's feature map is avg-pooled to a 3x5 grid and saved as <clip_id>.npy, shape (T, C, 3, 5), fp16.
The grid keeps enough spatial info to regress the accident box.
--flip also saves a mirrored copy (<clip_id>_flip.npy) for augmentation.
"""
import argparse

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
from tqdm import tqdm

from config import FRAMES, INDEX, FEAT_GRID, BACKBONES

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


class DinoGrid(torch.nn.Module):
    """DINOv2 patch tokens reshaped back into a (C, h, w) map."""

    def __init__(self):
        super().__init__()
        import timm
        self.vit = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True,
                                     num_classes=0, dynamic_img_size=True)
        self.patch = 14

    def forward(self, x):
        H, W = x.shape[2:]
        h, w = round(H / self.patch), round(W / self.patch)  # 180x320 -> 182x322, a 13x23 patch grid
        x = F.interpolate(x, size=(h * self.patch, w * self.patch), mode="bilinear", align_corners=False)
        tok = self.vit.forward_features(x)[:, self.vit.num_prefix_tokens:]
        return tok.transpose(1, 2).reshape(len(x), -1, h, w)


def build_backbone(device, name="resnet18"):
    if name == "dinov2":
        body = DinoGrid()
    else:
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        body = torch.nn.Sequential(*list(m.children())[:-2])  # drop avgpool + fc
    return body.eval().to(device)


def load_clip(clip_dir):
    files = sorted(clip_dir.glob("*.jpg"))
    return np.stack([cv2.imread(str(f))[:, :, ::-1] for f in files])


@torch.no_grad()
def embed(body, imgs, device, bs=64):
    mean, std = MEAN.to(device), STD.to(device)
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + bs])).to(device).permute(0, 3, 1, 2).float() / 255
        f = body((x - mean) / std)
        if f.shape[2] % FEAT_GRID[0] or f.shape[3] % FEAT_GRID[1]:
            f = f.cpu()  # MPS can only pool evenly divisible maps (DINOv2 gives 13x23)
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
    ap.add_argument("--backbone", default="resnet18", choices=list(BACKBONES))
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
    out_dir, _ = BACKBONES[args.backbone]
    print(f"{args.backbone} on {device} -> {out_dir}")
    body = build_backbone(device, args.backbone)
    df = pd.read_csv(INDEX)
    ids = df.clip_id.tolist()[args.shard::args.nshards]
    for cid in tqdm(ids, mininterval=30):
        out, out_f = out_dir / f"{cid}.npy", out_dir / f"{cid}_flip.npy"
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
