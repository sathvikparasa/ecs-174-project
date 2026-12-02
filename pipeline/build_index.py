"""Step 1: merge real + synthetic metadata into one index with train/val/test splits.

Train/test comes from the dataset's split_in_distribution column. About 15% of real train
is held out as val. Some videos are cut into several clips (real__X_0_00, real__X_5_00, ...),
so val is split by source video, otherwise the same scene ends up in train and val.
Synthetic clips are all train, test is real only.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config import DATA, INDEX, CLS2IDX


def main():
    real = pd.read_csv(DATA / "metadata-real.csv")
    syn = pd.read_csv(DATA / "metadata-synthetic.csv")

    real = real.assign(
        video=real.path, source="real",
        clip_id=real.path.str.replace("real_videos/", "real__").str.replace(".mp4", ""),
    )
    # source video = file name minus the _<n> clip suffixes
    real["group"] = real.path.str.replace("real_videos/", "").str.replace(r"(_\d+)*_\d+\.mp4$", "", regex=True)
    tr = real[real.split_in_distribution == "train"]
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=0)
    _, val_pos = next(sgkf.split(tr, tr.type, tr.group))
    real["split"] = real.split_in_distribution
    real.loc[tr.index[val_pos], "split"] = "val"
    assert not set(real.group[real.split == "val"]) & set(real.group[real.split == "train"])

    syn = syn.assign(
        video=syn.rgb_path, source="synthetic", split="train", rollover=0,
        clip_id="syn__" + syn.rgb_path.str.split("/").str[-1].str.replace(".mp4", ""),
    )
    syn["group"] = syn.clip_id

    cols = ["clip_id", "video", "source", "split", "type", "accident_time", "accident_frame",
            "x1", "y1", "x2", "y2", "center_x", "center_y", "duration", "no_frames",
            "height", "width", "rollover", "group"]
    df = pd.concat([real[cols], syn[cols]], ignore_index=True)
    df["label"] = df.type.map(CLS2IDX)
    assert df.clip_id.is_unique and df.label.notna().all()
    df.to_csv(INDEX, index=False)
    print(df.groupby(["split", "source"]).size())
    print(pd.crosstab(df.type, df.split))
    r = df[df.source == "real"]
    for sp in ("val", "test"):
        share = r[r.split == sp].group.isin(set(r.group[r.split == "train"])).mean()
        print(f"{sp}: {share:.1%} of clips share a video with train")


if __name__ == "__main__":
    main()
