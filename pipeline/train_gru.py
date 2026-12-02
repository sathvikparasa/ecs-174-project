"""Train an offline full-clip temporal baseline from frozen ResNet features."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, confusion_matrix

from config import FEATS, FRAMES, INDEX, MODELS, RESULTS, CLASSES


class FeatureClips(Dataset):
    def __init__(self, df, spatial="mean"):
        self.df = df.reset_index(drop=True)
        self.spatial = spatial

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        features = np.load(FEATS / f'{r.clip_id}.npy')
        times = np.load(FRAMES / r.clip_id / 'meta.npz')['times']
        if features.ndim != 4 or features.shape[1:] != (512, 3, 5) or len(features) != len(times) or not len(times):
            raise ValueError(f'Invalid features/timestamps for {r.clip_id}: {features.shape}, {len(times)} timestamps')
        features = features.astype(np.float32)
        if self.spatial == "mean":
            features = features.mean(axis=(2, 3))
        x = torch.from_numpy(features)
        t = torch.from_numpy(times.astype(np.float32))
        return x, t, float(r.accident_time), int(r.label), r.clip_id, r.source == "real"


def collate(batch):
    x, times, accident, labels, ids, real = zip(*batch)
    lengths = torch.tensor([len(t) for t in times], dtype=torch.long)
    return (pad_sequence(x, batch_first=True), pad_sequence(times, batch_first=True),
            lengths, torch.tensor(accident), torch.tensor(labels), ids, torch.tensor(real))


class TemporalGRU(nn.Module):
    def __init__(self, hidden=128, pooling="mean", spatial="mean"):
        super().__init__()
        self.pooling = pooling
        self.spatial = spatial
        if spatial == "grid":
            # Shared per-cell projection retains all 15 ordered positions.
            self.cell_projection = nn.Linear(512, 32)
            self.grid_projection = nn.Linear(3 * 5 * 32, 512)
        self.gru = nn.GRU(512, hidden, batch_first=True, bidirectional=True)
        self.time_head = nn.Linear(2 * hidden, 1)
        self.type_head = nn.Linear(2 * hidden, len(CLASSES))

    def forward(self, x, lengths):
        if self.spatial == "grid":
            x = x.permute(0, 1, 3, 4, 2)
            x = torch.relu(self.cell_projection(x)).flatten(start_dim=2)
            x = torch.relu(self.grid_projection(x))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed, _ = self.gru(packed)
        h, _ = pad_packed_sequence(packed, batch_first=True, total_length=x.size(1))
        mask = torch.arange(x.size(1), device=x.device)[None, :] < lengths.to(x.device)[:, None]
        time_logits = self.time_head(h).squeeze(-1).masked_fill(~mask, -1e9)
        if self.pooling == "time":
            pooled = (h * torch.softmax(time_logits, dim=1).unsqueeze(-1)).sum(dim=1)
        else:
            pooled = (h * mask.unsqueeze(-1)).sum(dim=1) / lengths.to(x.device).unsqueeze(1)
        return time_logits, self.type_head(pooled), mask


def batch_loss(time_logits, type_logits, mask, times, accident, labels, real, real_type_weight=1.0):
    # Normalize in log space so even clips far from their label remain well-defined.
    log_target = -0.5 * ((times - accident[:, None]) / 0.5).square()
    log_target = log_target.masked_fill(~mask, -1e9)
    target = torch.softmax(log_target, dim=1)
    time_loss = -(target * torch.log_softmax(time_logits, dim=1)).sum(dim=1).mean()
    type_losses = nn.functional.cross_entropy(type_logits, labels, reduction="none")
    weights = torch.where(real, real_type_weight, 1.0)
    type_loss = (type_losses * weights).sum() / weights.sum()
    return time_loss + type_loss


def run(model, loader, device, optimizer=None, real_type_weight=1.0):
    training = optimizer is not None
    model.train(training)
    losses, rows = [], []
    with torch.set_grad_enabled(training):
        for x, times, lengths, accident, labels, ids, real in loader:
            x, times, accident, labels = (v.to(device) for v in (x, times, accident, labels))
            logits, classes, mask = model(x, lengths)
            loss = batch_loss(logits, classes, mask, times, accident, labels, real.to(device), real_type_weight if training else 1.0)
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            losses.append((loss.item(), len(ids)))
            pred_t = times.gather(1, logits.argmax(dim=1, keepdim=True)).squeeze(1)
            for cid, pt, gt, pl, label in zip(ids, pred_t.cpu().tolist(), accident.cpu().tolist(), classes.argmax(1).cpu().tolist(), labels.cpu().tolist()):
                rows.append(dict(clip_id=cid, pred_time=pt, accident_time=gt, pred_label=pl, label=label))
    d = pd.DataFrame(rows)
    err = (d.pred_time - d.accident_time).abs()
    metrics = dict(loss=sum(v*n for v,n in losses)/sum(n for _,n in losses), n=len(d),
                   accuracy=float((d.pred_label == d.label).mean()),
                   macro_f1=float(f1_score(d.label, d.pred_label, labels=list(range(len(CLASSES))), average='macro', zero_division=0)),
                   time_mae=float(err.mean()), time_median=float(err.median()),
                   time_within_1s=float((err <= 1).mean()),
                   confusion=confusion_matrix(d.label, d.pred_label, labels=list(range(len(CLASSES)))).tolist())
    return metrics, d


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--spatial', choices=['mean', 'grid'], default='mean', help='Spatial feature handling')
    ap.add_argument('--pooling', choices=['mean', 'time'], default='mean', help='How the type head combines frame representations')
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--real-type-weight', type=float, default=1.0, help='Relative classification loss weight for real training clips')
    ap.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default='cpu')
    ap.add_argument('--limit-train', type=int, default=0, help='Use a small training subset for a smoke test')
    ap.add_argument('--limit-val', type=int, default=0, help='Use a small validation subset for a smoke test')
    ap.add_argument('--name', default='gru', help='Output filename prefix')
    ap.add_argument('--evaluate-test', action='store_true', help='Evaluate the selected validation checkpoint on test')
    args = ap.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.hidden < 1 or args.lr <= 0 or args.real_type_weight <= 0 or min(args.limit_train, args.limit_val) < 0:
        ap.error('epochs, batch size, hidden size and learning rate must be positive; limits must be nonnegative')
    if Path(args.name).name != args.name or args.name in ('.', '..'):
        ap.error('name must be a simple filename prefix')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    df = pd.read_csv(INDEX)
    train = df[df.split == 'train']; val = df[df.split == 'val']
    if args.limit_train: train = train.sample(min(args.limit_train, len(train)), random_state=args.seed)
    if args.limit_val: val = val.sample(min(args.limit_val, len(val)), random_state=args.seed)
    if train.empty or val.empty: raise ValueError('Train and validation splits must not be empty')
    def loader(data, shuffle=False):
        return DataLoader(FeatureClips(data, args.spatial), batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate)
    device = torch.device(args.device)
    model = TemporalGRU(args.hidden, args.pooling, args.spatial).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    checkpoint = MODELS / f'{args.name}_best.pt'
    best = float('inf')
    for epoch in range(1, args.epochs + 1):
        tr, _ = run(model, loader(train, True), device, optimizer, args.real_type_weight)
        va, _ = run(model, loader(val), device)
        print(f"epoch {epoch}/{args.epochs}: train loss {tr['loss']:.3f}; val loss {va['loss']:.3f}, accuracy {va['accuracy']:.3f}, macro F1 {va['macro_f1']:.3f}, time MAE {va['time_mae']:.2f}s", flush=True)
        if va['loss'] < best:
            best = va['loss']
            torch.save(dict(model=model.state_dict(), hidden=args.hidden, epoch=epoch, args=vars(args)), checkpoint)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(saved['model'])
    splits = [('val', val)]
    if args.evaluate_test:
        test = df[df.split == 'test']
        if test.empty: raise ValueError('Test split is empty')
        splits.append(('test', test))
    report = {}
    for name, subset in splits:
        report[name], predictions = run(model, loader(subset), device)
        predictions.to_csv(RESULTS / f'{args.name}_{name}_pred.csv', index=False)
    with open(RESULTS / f'{args.name}_metrics.json', 'w') as f:
        json.dump(dict(best_epoch=saved['epoch'], classes=CLASSES, metrics=report, args=vars(args)), f, indent=2)
    print(f'Saved checkpoint: {checkpoint}\nSaved predictions and metrics in {RESULTS}', flush=True)


if __name__ == '__main__':
    main()
