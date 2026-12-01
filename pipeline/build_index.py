"""Step 1: merge real + synthetic metadata into one index with train/val/test splits.

Protocol: the real `split_in_distribution` column defines train/test.  15% of
real-train (stratified by type) is held out as validation. All synthetic clips
are training data (sim-to-real), the test set is real-only.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import DATA, INDEX, CLS2IDX


def main():
    real = pd.read_csv(DATA / "metadata-real.csv")
    syn = pd.read_csv(DATA / "metadata-synthetic.csv")

    real = real.assign(
        video=real.path, source="real",
        clip_id=real.path.str.replace("real_videos/", "real__").str.replace(".mp4", ""),
    )
    _, val_idx = train_test_split(
        real.index[real.split_in_distribution == "train"],
        test_size=0.15, random_state=0,
        stratify=real.type[real.split_in_distribution == "train"],
    )
    real["split"] = real.split_in_distribution
    real.loc[val_idx, "split"] = "val"

    syn = syn.assign(
        video=syn.rgb_path, source="synthetic", split="train", rollover=0,
        clip_id="syn__" + syn.rgb_path.str.split("/").str[-1].str.replace(".mp4", ""),
    )

    cols = ["clip_id", "video", "source", "split", "type", "accident_time", "accident_frame",
            "x1", "y1", "x2", "y2", "center_x", "center_y", "duration", "no_frames",
            "height", "width", "rollover"]
    df = pd.concat([real[cols], syn[cols]], ignore_index=True)
    df["label"] = df.type.map(CLS2IDX)
    assert df.clip_id.is_unique and df.label.notna().all()
    df.to_csv(INDEX, index=False)
    print(df.groupby(["split", "source"]).size())
    print(pd.crosstab(df.type, df.split))


if __name__ == "__main__":
    main()
