import numpy as np
from sklearn.metrics import f1_score, confusion_matrix

from config import CLASSES


def box_iou(a, b):
    """a, b: (N, 4) arrays of x1,y1,x2,y2."""
    ix1, iy1 = np.maximum(a[:, 0], b[:, 0]), np.maximum(a[:, 1], b[:, 1])
    ix2, iy2 = np.minimum(a[:, 2], b[:, 2]), np.minimum(a[:, 3], b[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    ab = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    return inter / (aa + ab - inter + 1e-9)


def summarize(d, box_cols=("px1", "py1", "px2", "py2")):
    """d: predictions merged with index rows (needs label, accident_time, x1..y2)."""
    err = np.abs(d.pred_time - d.accident_time)
    gt = d[["x1", "y1", "x2", "y2"]].values
    pb = d[list(box_cols)].values
    iou = box_iou(pb, gt)
    cdist = np.hypot((pb[:, 0] + pb[:, 2]) / 2 - d.center_x, (pb[:, 1] + pb[:, 3]) / 2 - d.center_y)
    return dict(
        n=int(len(d)),
        acc=float((d.pred_label == d.label).mean()),
        macro_f1=float(f1_score(d.label, d.pred_label, average="macro", labels=range(len(CLASSES)))),
        confusion=confusion_matrix(d.label, d.pred_label, labels=range(len(CLASSES))).tolist(),
        time_mae=float(err.mean()), time_median=float(np.median(err)),
        time_within_0_5s=float((err <= 0.5).mean()), time_within_1s=float((err <= 1).mean()),
        time_within_2s=float((err <= 2).mean()),
        box_miou=float(iou.mean()), box_iou_gt_0_3=float((iou >= 0.3).mean()),
        box_iou_gt_0_5=float((iou >= 0.5).mean()), center_dist=float(cdist.mean()),
        center_hit=float(((pb[:, 0] <= d.center_x) & (d.center_x <= pb[:, 2]) &
                          (pb[:, 1] <= d.center_y) & (d.center_y <= pb[:, 3])).mean()),
    )
