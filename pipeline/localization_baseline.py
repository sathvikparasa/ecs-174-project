"""Validation-only fixed-box and highest-confidence vehicle localization baselines.

The fixed box averages real training labels. YOLO predicts the highest-confidence
vehicle box; if no detection or frame is available, use the fixed box and report
fallback counts. Predicted time uses the GRU, while labeled time is an oracle.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import DATA, FRAMES, INDEX, KEYFRAMES, RESULTS, ROOT, WEIGHTS, YOLO_WEIGHTS
from metrics import box_iou
from yolo_boxes import load_yolo, read_frame_at, run_yolo


def metrics(boxes, rows):
    gt = rows[['x1','y1','x2','y2']].to_numpy()
    iou = box_iou(boxes, gt)
    pred_center = (boxes[:, :2] + boxes[:, 2:]) / 2
    gt_center = rows[['center_x', 'center_y']].to_numpy()
    center_dist = np.linalg.norm(pred_center - gt_center, axis=1)
    hit = ((boxes[:,0] <= gt_center[:,0]) & (gt_center[:,0] <= boxes[:,2]) &
           (boxes[:,1] <= gt_center[:,1]) & (gt_center[:,1] <= boxes[:,3]))
    return {'n': len(rows), 'mean_iou': float(iou.mean()), 'iou_at_least_0_3': float((iou >= .3).mean()),
            'iou_at_least_0_5': float((iou >= .5).mean()), 'mean_center_distance_normalized': float(center_dist.mean()),
            'center_hit_rate': float(hit.mean())}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--predictions', type=Path, default=RESULTS/'gru_grouped_seed42_val_pred.csv')
    ap.add_argument('--name', default='localization_grouped')
    ap.add_argument('--limit', type=int, default=0, help='Optional number of clips for smoke testing')
    args=ap.parse_args()
    if Path(args.name).name != args.name or args.name in ('.','..') or args.limit < 0:
        ap.error('name must be a filename prefix and limit must be nonnegative')
    d=pd.read_csv(INDEX)
    train=d[(d.split=='train') & (d.source=='real')]
    val=d[(d.split=='val') & (d.source=='real')].copy()
    pred=pd.read_csv(args.predictions)
    if train.empty or val.empty or pred.clip_id.duplicated().any():
        raise ValueError('Training/validation data are empty or predictions contain duplicate clips')
    if set(pred.clip_id) != set(val.clip_id):
        raise ValueError('Predictions must match the current validation split exactly')
    val=val.merge(pred[['clip_id','pred_time']],on='clip_id',validate='one_to_one')
    if args.limit: val=val.head(args.limit)
    fixed=train[['x1','y1','x2','y2']].mean().to_numpy()
    detector=load_yolo()
    method_boxes={'fixed':[], 'pred_time':[], 'labeled_time_oracle':[]}
    fallbacks={'pred_time': {'frame_missing':0,'no_vehicle_detection':0}, 'labeled_time_oracle': {'frame_missing':0,'no_vehicle_detection':0}}
    records=[]
    for r in tqdm(list(val.itertuples()),desc='Validation clips'):
        method_boxes['fixed'].append(fixed)
        all_ts=np.load(FRAMES/r.clip_id/'meta.npz')['all_ts']
        pred_img=read_frame_at(r.video, r.pred_time, all_ts)
        oracle_img=cv2.imread(str(KEYFRAMES/f'{r.clip_id}.jpg'))
        record={'clip_id':r.clip_id,'pred_time':r.pred_time,'labeled_time':r.accident_time}
        for method,img in [('pred_time',pred_img),('labeled_time_oracle',oracle_img)]:
            if img is None:
                fallbacks[method]['frame_missing']+=1; box=fixed; status='missing_frame'
            else:
                dets=run_yolo(detector,img)
                # Exclude people and bicycles from the shared detector settings.
                dets=dets[np.isin(dets[:, 5], [2, 3, 5, 7])]
                if len(dets)==0:
                    fallbacks[method]['no_vehicle_detection']+=1; box=fixed; status='no_detection'
                else:
                    best=dets[np.argmax(dets[:,4])]; box=best[:4]; status='detected'
            method_boxes[method].append(box)
            record.update({f'{method}_{k}':float(v) for k,v in zip(['x1','y1','x2','y2'],box)})
            record[f'{method}_status']=status
        records.append(record)
    report={'fixed_box_training_source':'real train only', 'fixed_box':fixed.tolist(),
            'selection_rule':'highest detector-confidence vehicle box, fixed-box fallback',
            'metrics':{k:metrics(np.asarray(v),val) for k,v in method_boxes.items()},'fallbacks':fallbacks}
    out=RESULTS/f'{args.name}_metrics.json'
    with out.open('w') as f: json.dump(report,f,indent=2)
    pd.DataFrame(records).to_csv(RESULTS/f'{args.name}_predictions.csv',index=False)
    print(json.dumps(report,indent=2)); print('Saved:',out)


if __name__=='__main__': main()
