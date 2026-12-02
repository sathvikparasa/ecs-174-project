"""Compare nearby-vehicle pair localization to the original validation baseline.

Choose the highest minimum-confidence pair among near/touching pairs. If none,
select the highest-confidence single vehicle; if none, use the fixed train box.
An oracle candidate upper bound is diagnostic and uses validation box labels.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import FRAMES, INDEX, KEYFRAMES, RESULTS
from localization_baseline import metrics
from metrics import box_iou
from yolo_boxes import load_yolo, read_frame_at, run_yolo


def candidates(dets, fixed):
    d = dets[np.argsort(-dets[:, 4])][:25]
    singles = [row[:4] for row in d]
    pairs, scores = [], []
    for i in range(len(d)):
        for j in range(i + 1, len(d)):
            a, b = d[i, :4], d[j, :4]
            gap_x = max(a[0], b[0]) - min(a[2], b[2])
            gap_y = max(a[1], b[1]) - min(a[3], b[3])
            size = min(a[2]-a[0], a[3]-a[1], b[2]-b[0], b[3]-b[1])
            if max(gap_x, gap_y) < 0.5 * size:
                pairs.append(np.array([min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]))
                scores.append(min(d[i, 4], d[j, 4]))
    if pairs:
        chosen, status = pairs[int(np.argmax(scores))], 'pair'
    elif singles:
        chosen, status = singles[0], 'single'
    else:
        chosen, status = fixed, 'fixed'
    return chosen, status, np.asarray(singles + pairs if singles or pairs else [fixed])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--predictions',type=Path,default=RESULTS/'gru_grouped_seed42_val_pred.csv')
    ap.add_argument('--name',default='localization_pairs_grouped')
    ap.add_argument('--limit',type=int,default=0)
    args=ap.parse_args()
    if Path(args.name).name != args.name or args.name in ('.','..') or args.limit < 0: ap.error('invalid name or limit')
    df=pd.read_csv(INDEX); train=df[(df.split=='train') & (df.source=='real')]; val=df[(df.split=='val') & (df.source=='real')]
    pred=pd.read_csv(args.predictions)
    if train.empty or val.empty or pred.clip_id.duplicated().any() or set(pred.clip_id)!=set(val.clip_id): raise ValueError('Predictions must match the current validation split')
    val=val.merge(pred[['clip_id','pred_time']],on='clip_id',validate='one_to_one')
    if args.limit: val=val.head(args.limit)
    fixed=train[['x1','y1','x2','y2']].mean().to_numpy(); model=load_yolo()
    boxes={m:[] for m in ['pred_time','labeled_time_oracle','pred_time_best_candidate_oracle','labeled_time_best_candidate_oracle']}
    counts={m:{'pair':0,'single':0,'fixed':0,'missing_frame':0} for m in ['pred_time','labeled_time_oracle']}; records=[]
    for r in tqdm(list(val.itertuples()),desc='Validation clips'):
        ts=np.load(FRAMES/r.clip_id/'meta.npz')['all_ts']
        imgs={'pred_time':read_frame_at(r.video,r.pred_time,ts),'labeled_time_oracle':cv2.imread(str(KEYFRAMES/f'{r.clip_id}.jpg'))}
        rec={'clip_id':r.clip_id}
        for method,img in imgs.items():
            if img is None:
                chosen,status,options=fixed,'missing_frame',np.array([fixed])
            else:
                d=run_yolo(model,img); d=d[np.isin(d[:,5],[2,3,5,7])]
                chosen,status,options=candidates(d,fixed)
            gt=np.array([[r.x1,r.y1,r.x2,r.y2]])
            scores=box_iou(options,np.repeat(gt,len(options),axis=0))
            oracle=options[np.argmax(scores)]
            boxes[method].append(chosen)
            oracle_name='pred_time_best_candidate_oracle' if method=='pred_time' else 'labeled_time_best_candidate_oracle'
            boxes[oracle_name].append(oracle); counts[method][status]+=1
            rec[method+'_status']=status; rec[method+'_num_candidates']=len(options)
            rec.update({method+'_'+k:float(v) for k,v in zip(['x1','y1','x2','y2'],chosen)})
        records.append(rec)
    report={'rule':'highest minimum confidence among near/touching pairs; otherwise highest-confidence single; otherwise fixed real-training mean box',
            'candidate_oracle':'highest IoU candidate selected using validation ground truth; diagnostic upper bound only',
            'metrics':{k:metrics(np.asarray(v),val) for k,v in boxes.items()},'selection_counts':counts}
    with (RESULTS/f'{args.name}_metrics.json').open('w') as f: json.dump(report,f,indent=2)
    pd.DataFrame(records).to_csv(RESULTS/f'{args.name}_predictions.csv',index=False)
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
