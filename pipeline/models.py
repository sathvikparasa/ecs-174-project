"""Models that run on the precomputed ResNet-18 features.

Every model has the same input projection and the same three heads (type, time, box).
Only the temporal part in the middle changes: mlp, tcn, gru or transformer.
"""
import math

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from config import FEAT_DIM, SAMPLE_FPS, CLASSES


class MLP(nn.Module):
    # baseline: looks at each frame on its own
    def __init__(self, d, drop):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))

    def forward(self, x, mask, times):
        return x + self.net(x)


class TCN(nn.Module):
    def __init__(self, d, drop, k=5, dilations=(1, 2, 4)):
        super().__init__()
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv1d(d, d, k, padding=dl * (k - 1) // 2, dilation=dl), nn.GroupNorm(1, d),
                          nn.GELU(), nn.Dropout(drop))
            for dl in dilations)

    def forward(self, x, mask, times):
        m = mask.unsqueeze(1).float()
        y = x.transpose(1, 2) * m
        for blk in self.blocks:
            y = (y + blk(y)) * m  # zero the padding after every block
        return y.transpose(1, 2)


class GRU(nn.Module):
    def __init__(self, d, drop):
        super().__init__()
        self.gru = nn.GRU(d, d // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=drop)

    def forward(self, x, mask, times):
        packed = pack_padded_sequence(x, mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
        y, _ = self.gru(packed)
        y, _ = pad_packed_sequence(y, batch_first=True, total_length=x.shape[1])
        return x + y


class Transformer(nn.Module):
    def __init__(self, d, drop, layers=2, heads=4):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.d = d

    def pos(self, times):
        # sinusoidal encoding of the frame's actual timestamp
        p = (times * SAMPLE_FPS).unsqueeze(-1)
        div = torch.exp(torch.arange(0, self.d, 2, device=times.device) * (-math.log(10000.0) / self.d))
        pe = torch.zeros(*times.shape, self.d, device=times.device)
        pe[..., 0::2], pe[..., 1::2] = torch.sin(p * div), torch.cos(p * div)
        return pe

    def forward(self, x, mask, times):
        return self.enc(x + self.pos(times), src_key_padding_mask=~mask)


TEMPORAL = {"mlp": MLP, "tcn": TCN, "gru": GRU, "transformer": Transformer}


class Net(nn.Module):
    def __init__(self, temporal="tcn", cells=15, d=128, drop=0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(FEAT_DIM), nn.Dropout(drop), nn.Linear(FEAT_DIM, d), nn.GELU())
        self.cell_emb = nn.Parameter(torch.zeros(cells, d))
        self.temporal = TEMPORAL[temporal](d, drop)
        self.time_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.type_head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(drop), nn.Linear(2 * d, d), nn.GELU(),
                                       nn.Linear(d, len(CLASSES)))
        self.box_head = nn.Sequential(nn.LayerNorm(cells * d + d), nn.Dropout(drop), nn.Linear(cells * d + d, 256),
                                      nn.GELU(), nn.Linear(256, 4))

    def forward(self, feats, mask, times):
        g = self.proj(feats.flatten(3).transpose(2, 3)) + self.cell_emb  # (B, T, cells, d)
        h = self.temporal(g.mean(2), mask, times)                        # (B, T, d)

        logits = self.time_head(h).squeeze(-1).masked_fill(~mask, float("-inf"))
        p = logits.softmax(1)

        # type uses both the frames around the predicted crash and the whole clip
        mf = mask.unsqueeze(-1).float()
        at_crash = (p.unsqueeze(-1) * h).sum(1)
        avg = (h * mf).sum(1) / mf.sum(1).clamp(min=1)
        type_logits = self.type_head(torch.cat([at_crash, avg], -1))
        return dict(time_logits=logits, time_prob=p, type_logits=type_logits, g=g, h=h)

    def box_at(self, out, idx):
        """Predict the box (x1, y1, x2, y2 in [0, 1]) from frame idx of each clip."""
        b = torch.arange(len(idx), device=idx.device)
        z = torch.cat([out["g"][b, idx].flatten(1), out["h"][b, idx]], -1)
        r = self.box_head(z)
        c, wh = r[:, :2].sigmoid(), r[:, 2:].sigmoid()
        return torch.cat([(c - wh / 2).clamp(0, 1), (c + wh / 2).clamp(0, 1)], -1)


def time_loss(logits, target, mask):
    logp = logits.masked_fill(~mask, -1e4).log_softmax(1)
    return -(target * logp).sum(1).mean()
