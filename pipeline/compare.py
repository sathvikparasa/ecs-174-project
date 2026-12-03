"""Table of every training run in work/results/, best val score first.

  python compare.py                # all runs
  python compare.py c3d            # only runs whose name contains "c3d"
"""
import json
import sys

import pandas as pd

from config import RESULTS

ARCH = ["channels", "blocks", "kt", "stem_kt", "size", "model", "data", "num_frames", "epochs", "lr"]


def main():
    pat = sys.argv[1] if len(sys.argv) > 1 else ""
    rows = []
    for p in sorted(RESULTS.glob("*_log.json")):
        name = p.name[:-len("_log.json")]
        if pat not in name:
            continue
        log = json.load(open(p))
        v = log.get("final", {}).get("val", {})
        a = log.get("args", {})
        rows.append(dict(name=name, **{k: a[k] for k in ARCH if k in a}, params_M=log.get("params", 0) / 1e6,
                         best_ep=log.get("best_epoch"),
                         score=(v.get("macro_f1", 0) + v.get("time_within_1s", 0) + v.get("box_miou", 0)) / 3,
                         f1=v.get("macro_f1"), acc=v.get("acc"), t1s=v.get("time_within_1s"),
                         t_mae=v.get("time_mae"), miou=v.get("box_miou")))
    if not rows:
        print(f"no runs in {RESULTS}")
        return
    df = pd.DataFrame(rows).sort_values("score", ascending=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
