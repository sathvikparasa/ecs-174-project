"""Quick check that the labels line up with the frames.

For a few random real and synthetic clips, draws the frame at the accident time (with the box)
next to the frames 0.5 s before and after. The crash should be in the middle column, inside the box.

  python sanity_check.py --n 4
"""
import argparse

import cv2
import numpy as np
import pandas as pd

from config import CLASSES, FRAMES, INDEX, RESULTS
from dataset import ClipFrames


def to_bgr(frame):
    return np.ascontiguousarray((frame.permute(1, 2, 0).numpy()[:, :, ::-1] * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4, help="clips per source")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(INDEX)
    df = df[df.clip_id.map(lambda c: (FRAMES / c / "meta.npz").exists())]
    picks = pd.concat([g.sample(min(args.n, len(g)), random_state=args.seed) for _, g in df.groupby("source")])
    ds = ClipFrames(picks)

    rows = []
    for i in range(len(ds)):
        it = ds[i]
        T, k = len(it["times"]), it["time_idx"]
        tiles = []
        for j in (k - 2, k, k + 2):
            j = min(max(j, 0), T - 1)
            img = to_bgr(it["frames"][j])
            H, W = img.shape[:2]
            if j == k:
                x1, y1, x2, y2 = (it["box"].numpy() * [W, H, W, H]).astype(int)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img, f"t={it['times'][j]:.2f}s", (5, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            tiles.append(img)
        row = np.hstack(tiles)
        label = f"{it['clip_id']}  {CLASSES[it['label']]}  acc={it['accident_time']:.2f}s  T={T}"
        cv2.putText(row, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        rows.append(row)
        print(f"{label}  frame_t={it['times'][k]:.2f}s  |dt|={abs(it['times'][k] - it['accident_time']):.3f}s")

    out = RESULTS / "sanity_check.jpg"
    cv2.imwrite(str(out), np.vstack(rows))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
