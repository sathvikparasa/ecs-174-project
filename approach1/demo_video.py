"""Demo video for the presentation: the final model on a few held-out test clips.

Each example plays the clip around the crash with the model's crash-probability curve underneath. Green is the
ground truth, red is the model. The video freezes briefly at the predicted crash time and shows both boxes.

  python demo_video.py                 # writes work/figures/demo.mp4
"""
import cv2
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from config import DATA, FRAMES, RESULTS, CLASSES
from metrics import box_iou
import figures as F

W, VH, SH = 1280, 720, 192          # canvas width, video height, curve strip height
FPS, FREEZE = 30, 1.4               # output frame rate, seconds paused at the predicted crash
GREEN, RED = (61, 138, 82), (181, 68, 59)
SERIF = findfont(FontProperties(family="STIX Two Text"))
font = lambda s: ImageFont.truetype(SERIF, s)


def pick_examples(d):
    d = d.assign(err=(d.pred_time - d.accident_time).abs(), ok=d.pred_label == d.label,
                 iou=box_iou(d[["px1", "py1", "px2", "py2"]].values, d[["x1", "y1", "x2", "y2"]].values))
    d = d[d.dur.between(10, 40)]
    good = d[d.ok & (d.err < 0.4) & (d.iou > 0.4)]
    rows = [good[good.label == CLASSES.index(c)].sort_values("iou", ascending=False).iloc[0]
            for c in ("t-bone", "single", "head-on") if (good.label == CLASSES.index(c)).any()]
    rows.append(d[~d.ok & (d.err < 0.5) & (d.label == CLASSES.index("rear-end"))].sort_values("err").iloc[0])
    rows.append(d[d.ok & d.err.between(3, 8)].sort_values("err").iloc[0])
    kinds = ["Correct"] * (len(rows) - 2) + ["Wrong type", "Wrong time"]
    return list(zip(rows, kinds))


def strip_image(t, p, r, t0, t1):
    """Crash-probability curve for the played window; returns an RGB array and a time -> x-pixel function."""
    fig = plt.figure(figsize=(W / 100, SH / 100), dpi=100)
    ax = fig.add_axes([0.06, 0.3, 0.9, 0.58])
    m = (t >= t0) & (t <= t1)
    ax.fill_between(t[m], p[m], color="#d9d9d9", lw=0)
    ax.plot(t[m], p[m], color=F.INK, lw=1.3)
    ax.axvline(r.accident_time, color=F.GREEN, lw=2.2)
    ax.axvline(r.pred_time, color=F.RED, lw=2.2, ls=(0, (3, 2)))
    ax.set_xlim(t0, t1)
    ax.set_ylim(0, p[m].max() * 1.15)
    ax.set_yticks([])
    ax.grid(False)
    ax.set_xlabel("Time (s)", fontsize=11)
    ax.set_title("Crash probability", fontsize=11, loc="left", color=F.MUTED, pad=4)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return img, lambda x: int(round((0.06 + 0.9 * (x - t0) / (t1 - t0)) * W))


def frames(video, all_ts, t0, t1):
    """Yield (timestamp, BGR frame) for the source frames between t0 and t1."""
    cap = cv2.VideoCapture(str(DATA / video))
    for ts in all_ts:
        ok, f = cap.read()
        if not ok or ts > t1 + 0.2:
            break
        if ts >= t0 - 0.2:
            yield ts, f
    cap.release()


def fit_frame(f):
    h, w = f.shape[:2]
    s = min(W / w, VH / h)
    f = cv2.resize(f, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    out = np.zeros((VH, W, 3), np.uint8)
    y, x = (VH - f.shape[0]) // 2, (W - f.shape[1]) // 2
    out[y:y + f.shape[0], x:x + f.shape[1]] = f[:, :, ::-1]
    return out, (x, y, f.shape[1], f.shape[0])


def draw_box(dr, b, area, color, label, below=False):
    x, y, w, h = area
    x1, y1, x2, y2 = x + b[0] * w, y + b[1] * h, x + b[2] * w, y + b[3] * h
    dr.rectangle([x1, y1, x2, y2], outline=color, width=4)
    f = font(20)
    tw = dr.textlength(label, font=f)
    ty = y2 if below else y1 - 28
    dr.rectangle([x1, ty, x1 + tw + 12, ty + 28], fill=color)
    dr.text((x1 + 6, ty + 1), label, font=f, fill="white")


def compose(frame, area, strip, tx, now, r, k, n, kind):
    img = Image.new("RGB", (W, VH + SH), "white")
    img.paste(Image.fromarray(frame), (0, 0))
    img.paste(Image.fromarray(strip), (0, VH))
    dr = ImageDraw.Draw(img, "RGBA")
    if abs(now - r.accident_time) < 0.6:
        draw_box(dr, (r.x1, r.y1, r.x2, r.y2), area, GREEN, "true")
    if abs(now - r.pred_time) < 0.6:
        draw_box(dr, (r.px1, r.py1, r.px2, r.py2), area, RED, "model", below=True)
    # header
    dr.rectangle([0, 0, W, 92], fill=(0, 0, 0, 165))
    dr.text((24, 10), f"Test clip {k}/{n}  ·  {kind}", font=font(22), fill=(225, 225, 225))
    truth = f"True:  {F.NAMES[CLASSES[r.label]]},  crash at {r.accident_time:.1f} s"
    pred = f"Model:  {F.NAMES[CLASSES[r.pred_label]]},  crash at {r.pred_time:.1f} s"
    dr.rectangle([24, 52, 40, 68], fill=GREEN)
    dr.text((50, 44), truth, font=font(26), fill="white")
    dr.rectangle([W // 2 + 10, 52, W // 2 + 26, 68], fill=RED)
    dr.text((W // 2 + 36, 44), pred, font=font(26), fill="white")
    dr.text((W - 130, 10), f"t = {now:4.1f} s", font=font(22), fill=(225, 225, 225))
    # cursor on the curve
    x = tx(now)
    dr.line([x, VH + 8, x, VH + SH - 52], fill=(34, 34, 34), width=2)
    return np.asarray(img)


def card(lines, secs, writer):
    img = Image.new("RGB", (W, VH + SH), "white")
    dr = ImageDraw.Draw(img)
    y = (VH + SH) // 2 - 40 * len(lines) // 2 - 20
    for text, size, color in lines:
        tw = dr.textlength(text, font=font(size))
        dr.text(((W - tw) / 2, y), text, font=font(size), fill=color)
        y += size + 22
    a = np.asarray(img)
    for _ in range(int(secs * FPS)):
        writer.append_data(a)


def main():
    _, _, final, _, _ = F.load()
    curves = np.load(RESULTS / "final_test_timeprob.npz")
    meta = pd.read_csv(F.INDEX)[["clip_id", "video"]]
    final = final.drop(columns=[c for c in ("video",) if c in final]).merge(meta, on="clip_id")
    ex = pick_examples(final)
    out = F.OUT / "demo.mp4"
    writer = imageio.get_writer(out, fps=FPS, codec="libx264", quality=8, macro_block_size=8)
    card([("Traffic-accident detection from CCTV", 44, F.INK),
          ("Final model on held-out test clips", 28, F.MUTED),
          ("green = ground truth      red = model", 26, F.MUTED)], 3.0, writer)
    for k, (r, kind) in enumerate(ex, 1):
        t, p = curves[r.clip_id]
        all_ts = np.load(FRAMES / r.clip_id / "meta.npz")["all_ts"]
        t0 = max(0.0, min(r.accident_time, r.pred_time) - 3.0)
        t1 = min(float(all_ts[-1]), max(r.accident_time, r.pred_time) + 2.0)
        strip, tx = strip_image(t, p, r, t0, t1)
        src = frames(r.video, all_ts, t0, t1)
        cur_ts, cur = next(src)
        nxt = next(src, None)
        paused = set()
        now = t0
        while now <= t1:
            while nxt is not None and nxt[0] <= now:
                cur_ts, cur = nxt
                nxt = next(src, None)
            fr, area = fit_frame(cur)
            img = compose(fr, area, strip, tx, now, r, k, len(ex), kind)
            writer.append_data(img)
            # freeze at the predicted time, and at the true time if they are far apart
            for stop in (r.pred_time, r.accident_time):
                if stop not in paused and now >= stop and (stop == r.pred_time or abs(stop - r.pred_time) > 1.0):
                    paused.add(stop)
                    for _ in range(int(FREEZE * FPS)):
                        writer.append_data(img)
            now += 1 / FPS
        print(f"{k}. {r.clip_id}  {kind}  true {CLASSES[r.label]} @{r.accident_time:.1f}  "
              f"pred {CLASSES[r.pred_label]} @{r.pred_time:.1f}")
    writer.close()
    print("wrote", out)


if __name__ == "__main__":
    main()
