"""Step 2: decode every clip once and keep frames on a fixed time grid.

* Frames are sampled at SAMPLE_FPS using the *decoded timestamps*
  (CAP_PROP_POS_MSEC). Many real clips are variable-frame-rate, so
  frame_idx / fps does not match `accident_time`; the timestamps do.
* Each kept frame is resized to FRAME_H x FRAME_W and saved as JPEG.
* meta.npz stores, for each kept frame, its timestamp and original frame index.
* The full-resolution frame at the labelled accident frame is saved to
  keyframes/ (used to fit the YOLO box selector).

Usage: python extract_frames.py [--workers 6] [--limit N]
"""
import argparse
from multiprocessing import Pool

import cv2

cv2.setNumThreads(1)  # workers already run in parallel
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import DATA, FRAMES, KEYFRAMES, INDEX, SAMPLE_FPS, FRAME_H, FRAME_W, KEYFRAME_MAX_W


def process(row):
    clip_id, video, acc_frame = row
    out = FRAMES / clip_id
    if (out / "meta.npz").exists():
        return clip_id, "skip"
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(DATA / video))
    if not cap.isOpened():
        return clip_id, "open-failed"

    step = 1.0 / SAMPLE_FPS
    next_t = 0.0
    times, idxs, all_ts = [], [], []
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        all_ts.append(t)
        keep = t + 1e-6 >= next_t
        if keep or i == acc_frame:
            ok, frame = cap.retrieve()
            if not ok:
                i += 1
                continue
            if keep:
                small = cv2.resize(frame, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(out / f"{len(times):05d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 90])
                times.append(t)
                idxs.append(i)
                while next_t <= t + 1e-6:
                    next_t += step
            if i == acc_frame:
                h, w = frame.shape[:2]
                if w > KEYFRAME_MAX_W:
                    frame = cv2.resize(frame, (KEYFRAME_MAX_W, int(h * KEYFRAME_MAX_W / w)),
                                       interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(KEYFRAMES / f"{clip_id}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        i += 1
    cap.release()
    if not times:
        return clip_id, "no-frames"
    # meta.npz marks the clip as done, so write it to a temp file first
    np.savez(out / "meta.tmp.npz", times=np.array(times, np.float32), frame_idx=np.array(idxs, np.int32),
             all_ts=np.array(all_ts, np.float32))
    (out / "meta.tmp.npz").replace(out / "meta.npz")
    return clip_id, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    df = pd.read_csv(INDEX)
    if args.limit:
        df = df.sample(args.limit, random_state=0)
    rows = list(zip(df.clip_id, df.video, df.accident_frame.astype(int)))
    status = {}
    with Pool(args.workers) as pool:
        for cid, st in tqdm(pool.imap_unordered(process, rows, chunksize=2), total=len(rows)):
            status[cid] = st
    bad = {k: v for k, v in status.items() if v not in ("ok", "skip")}
    print("done", len(status), "failed:", bad)


if __name__ == "__main__":
    main()
