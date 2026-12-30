#!/usr/bin/env python3
"""Recognition accuracy with and without the on-screen trajectory preview.

Section 5.2 para 5; Table 3 row 13 (82.6% with vs 83.5% without the preview; paired Wilcoxon
over participants). Uses per-stroke correctness of the validation-weighted blend in
results/stroke_kinematics/gesture_kinematics.csv; writes results/preview_effect/spatial_stats.csv.
Run: python3 preview_effect.py
"""

import _setup  # noqa: F401
import os

import numpy as np
import pandas as pd
from scipy import stats

import paths

OUT = paths.out_dir("results", "preview_effect")
DF = pd.read_csv(paths.out_file("results", "stroke_kinematics", "gesture_kinematics.csv"))
DF = DF[DF["correct"].notna()].copy()
STATS = []


def sp_04_guided_delta():
    """Per-participant accuracy in guided (preview) and unguided sessions, paired Wilcoxon."""
    g = DF[DF["guided"]]
    u = DF[~DF["guided"]]
    pg = g.groupby("subject")["correct"].mean()
    pu = u.groupby("subject")["correct"].mean()
    common = pg.index.intersection(pu.index)
    w, p = stats.wilcoxon(pg[common], pu[common])
    STATS.append(("guided vs unguided (overall, per-wearer Wilcoxon)",
                  f"{pg.mean()*100:.1f}% vs {pu.mean()*100:.1f}%, p={p:.3f}"))


def main():
    np.random.seed(42)
    sp_04_guided_delta()
    pd.DataFrame(STATS, columns=["test", "result"]).to_csv(
        os.path.join(OUT, "spatial_stats.csv"), index=False)
    print(f"\nspatial suite -> {OUT}")


if __name__ == "__main__":
    main()
