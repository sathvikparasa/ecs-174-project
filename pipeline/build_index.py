"""Build a source-grouped train/validation index with the official real test set.

Source IDs are inferred from filenames, so grouping is conservative and should
be checked against source metadata if it becomes available. Real official-train
clips whose inferred source appears in official test are marked excluded.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from config import DATA, INDEX, CLS2IDX, ROOT


def source_id(path):
    """Infer a source from an 11-character video ID plus numeric suffixes.

    For other names, remove only the final numeric clip suffix. This is a
    heuristic, not proof of shared or distinct underlying footage.
    """
    import re
    stem = Path(path).stem
    match = re.fullmatch(r'([A-Za-z0-9_-]{11})(?:_\d+)+', stem)
    return match.group(1) if match else re.sub(r'_\d+$', '', stem)


def group_split(real, candidates=1000, seed=0):
    real = real.copy()
    real['source_group'] = real.path.map(source_id)
    official_test = real.split_in_distribution.eq('test')
    official_train = real.split_in_distribution.eq('train')
    if not (official_test | official_train).all():
        raise ValueError('Unexpected official split value')
    test_sources = set(real.loc[official_test, 'source_group'])
    excluded = official_train & real.source_group.isin(test_sources)
    pool = real.loc[official_train & ~excluded]
    # Choose a deterministic candidate close to 15% of clips overall and per
    # class; groups, not individual clips, remain the indivisible unit.
    splitter = GroupShuffleSplit(n_splits=candidates, test_size=0.15, random_state=seed)
    class_counts = pool.type.value_counts()
    best_score, best_indices = float('inf'), None
    for train_idx, val_idx in splitter.split(pool, groups=pool.source_group):
        v = pool.iloc[val_idx]
        counts = v.type.value_counts().reindex(class_counts.index, fill_value=0)
        if (counts == 0).any() or (counts == class_counts).any():
            continue
        score = abs(len(v) / len(pool) - 0.15) + np.abs(counts / class_counts - 0.15).mean()
        if score < best_score:
            best_score, best_indices = score, val_idx
    if best_indices is None:
        raise ValueError('No grouped split has every class in both training and validation')
    real['split'] = 'test'
    real.loc[official_train, 'split'] = 'train'
    real.loc[excluded, 'split'] = 'excluded'
    real.loc[pool.iloc[best_indices].index, 'split'] = 'val'
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        a_groups = set(real.loc[real.split.eq(a), 'source_group'])
        b_groups = set(real.loc[real.split.eq(b), 'source_group'])
        if a_groups & b_groups:
            raise ValueError(f'Source group overlap between {a} and {b}')
    return real


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=INDEX)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'splits' / 'grouped_in_distribution.csv')
    args = parser.parse_args()
    real = pd.read_csv(DATA / 'metadata-real.csv')
    syn = pd.read_csv(DATA / 'metadata-synthetic.csv')
    real = real.assign(video=real.path, source='real',
                       clip_id=real.path.str.replace('real_videos/', 'real__', regex=False).str.replace('.mp4', '', regex=False))
    real = group_split(real)
    syn = syn.assign(video=syn.rgb_path, source='synthetic', split='train', rollover=0,
                     source_group='', clip_id='syn__' + syn.rgb_path.str.split('/').str[-1].str.replace('.mp4', '', regex=False))
    cols = ['clip_id', 'video', 'source', 'source_group', 'split', 'type', 'accident_time', 'accident_frame',
            'x1', 'y1', 'x2', 'y2', 'center_x', 'center_y', 'duration', 'no_frames', 'height', 'width', 'rollover']
    df = pd.concat([real[cols], syn[cols]], ignore_index=True)
    df['label'] = df.type.map(CLS2IDX)
    if not df.clip_id.is_unique or df.label.isna().any():
        raise ValueError('Duplicate clip IDs or unknown labels')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    df[['clip_id', 'video', 'source', 'source_group', 'split', 'type']].to_csv(args.manifest, index=False)
    print('Split counts:')
    print(df.groupby(['split', 'source']).size().to_string())
    print('\nClass counts by split:')
    print(pd.crosstab(df['type'], df['split']).to_string())
    print(f'\nIndex: {args.output}\nManifest: {args.manifest}')


if __name__ == '__main__':
    main()
