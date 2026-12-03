"""3D CNN trained from scratch on the raw frames (dataset.ClipFrames), no pretrained backbone.

The architecture is set from the command line (see train3d.py) so different layer
combinations can be tried without editing code:

  channels  output channels of each stage, e.g. 32,64,128,256
  blocks    residual blocks per stage,     e.g. 1,1,1,1
  kt        temporal kernel size of the residual blocks (odd)
  stem_kt   temporal kernel size of the stem conv (odd)
  size      frames are resized to this (H, W) on the GPU before the network

Time is never strided: only space is downsampled, so the network outputs one feature
vector per input frame. That is what the per-frame time head needs, and it lets
evaluation run on a whole clip of any length.

The three heads (type / time / box) and their outputs match models.Net, so train3d.py
reuses train.py's losses, metrics and prediction format.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CLASSES

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Block3D(nn.Module):
    """Residual block: two (kt x 3 x 3) convs. Spatial stride on the first conv only."""

    def __init__(self, cin, cout, kt, stride):
        super().__init__()
        pt = kt // 2
        self.c1 = nn.Conv3d(cin, cout, (kt, 3, 3), (1, stride, stride), (pt, 1, 1), bias=False)
        self.n1 = nn.BatchNorm3d(cout)
        self.c2 = nn.Conv3d(cout, cout, (kt, 3, 3), 1, (pt, 1, 1), bias=False)
        self.n2 = nn.BatchNorm3d(cout)
        self.skip = nn.Identity()
        if cin != cout or stride != 1:
            self.skip = nn.Sequential(nn.Conv3d(cin, cout, 1, (1, stride, stride), bias=False), nn.BatchNorm3d(cout))

    def forward(self, x):
        y = F.relu(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        return F.relu(y + self.skip(x))


class Net3D(nn.Module):
    def __init__(self, channels=(32, 64, 128, 256), blocks=(1, 1, 1, 1), kt=3, stem_kt=3, size=(112, 200),
                 d=128, drop=0.3, grid=(3, 5)):
        super().__init__()
        assert len(channels) == len(blocks), "need one block count per stage"
        assert kt % 2 and stem_kt % 2, "temporal kernels must be odd so frames stay aligned"
        self.size, self.grid = tuple(size), tuple(grid)
        c0 = channels[0]
        self.stem = nn.Sequential(
            nn.Conv3d(3, c0, (stem_kt, 7, 7), (1, 2, 2), (stem_kt // 2, 3, 3), bias=False),
            nn.BatchNorm3d(c0), nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)))
        layers, cin = [], c0
        for i, (c, n) in enumerate(zip(channels, blocks)):
            for j in range(n):
                layers.append(Block3D(cin, c, kt, stride=2 if (i > 0 and j == 0) else 1))
                cin = c
        self.blocks = nn.ModuleList(layers)
        C, cells = cin, grid[0] * grid[1]

        self.frame_proj = nn.Sequential(nn.LayerNorm(C), nn.Dropout(drop), nn.Linear(C, d), nn.GELU())
        self.cell_proj = nn.Sequential(nn.LayerNorm(C), nn.Linear(C, d), nn.GELU())
        self.time_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.type_head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(drop), nn.Linear(2 * d, d), nn.GELU(),
                                       nn.Linear(d, len(CLASSES)))
        self.box_head = nn.Sequential(nn.LayerNorm(cells * d + d), nn.Dropout(drop), nn.Linear(cells * d + d, 256),
                                      nn.GELU(), nn.Linear(256, 4))

    def backbone(self, frames, mask):
        """frames (B, T, 3, H, W) in [0, 1] -> feature map (B, C, T, h, w)."""
        B, T = frames.shape[:2]
        x = frames.flatten(0, 1)
        x = F.interpolate(x, self.size, mode="bilinear", align_corners=False)
        x = (x - MEAN.to(x)) / STD.to(x)
        x = x.view(B, T, 3, *self.size).transpose(1, 2)  # (B, 3, T, H, W)
        m = mask[:, None, :, None, None].to(x.dtype)
        x = self.stem(x * m) * m
        for blk in self.blocks:
            x = blk(x) * m  # keep padded frames at zero, like conv zero-padding
        return x

    def forward(self, frames, mask, times):
        x = self.backbone(frames, mask)
        B, C, T = x.shape[:3]
        cellmap = F.adaptive_avg_pool3d(x, (T, *self.grid))                  # (B, C, T, gh, gw)
        g = self.cell_proj(cellmap.permute(0, 2, 3, 4, 1).flatten(2, 3))     # (B, T, cells, d)
        h = self.frame_proj(x.mean((3, 4)).transpose(1, 2))                  # (B, T, d)

        logits = self.time_head(h).squeeze(-1).float().masked_fill(~mask, float("-inf"))
        p = logits.softmax(1)

        # type uses both the frames around the predicted crash and the whole clip
        mf = mask.unsqueeze(-1).to(h.dtype)
        at_crash = (p.unsqueeze(-1).to(h.dtype) * h).sum(1)
        avg = (h * mf).sum(1) / mf.sum(1).clamp(min=1)
        type_logits = self.type_head(torch.cat([at_crash, avg], -1))
        return dict(time_logits=logits, time_prob=p, type_logits=type_logits, g=g, h=h)

    def box_at(self, out, idx):
        """Predict the box (x1, y1, x2, y2 in [0, 1]) from frame idx of each clip."""
        b = torch.arange(len(idx), device=idx.device)
        z = torch.cat([out["g"][b, idx].flatten(1), out["h"][b, idx]], -1)
        r = self.box_head(z).float()
        c, wh = r[:, :2].sigmoid(), r[:, 2:].sigmoid()
        return torch.cat([(c - wh / 2).clamp(0, 1), (c + wh / 2).clamp(0, 1)], -1)
