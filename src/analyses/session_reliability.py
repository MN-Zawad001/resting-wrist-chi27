#!/usr/bin/env python3
"""Session-to-session reliability of recognition accuracy within participants, ICC(1).

Section 5.2 para 5; Table 3 row 13; Section 6.5 (ICC = 0.10). Uses per-stroke correctness of the
validation-weighted blend in results/stroke_kinematics/gesture_kinematics.csv; writes
results/session_reliability/statistics_a3.csv. Run: python3 session_reliability.py
"""

import _setup  # noqa: F401
import os

import numpy as np
import pandas as pd

import paths

OUT = paths.out_dir("results", "session_reliability")
DF = pd.read_csv(paths.out_file("results", "stroke_kinematics", "gesture_kinematics.csv"))
DF = DF[DF["correct"].notna()].copy()
ROWS = []


def track(family, test, statistic, effect, p, where):
    ROWS.append(dict(family=family, test=test, statistic=statistic,
                     effect_size=effect, p_value=p, reported_in=where))


def reliability():
    """One-way random-effects ICC(1) of per-session accuracy, sessions nested in participants."""
    sess = DF.groupby(["subject", "session"])["correct"].mean().reset_index()
    grand = sess["correct"].mean()
    groups = [g["correct"].values for _, g in sess.groupby("subject")]
    # k is the mean number of sessions per participant (four to six)
    k = np.mean([len(g) for g in groups])
    n = len(groups)
    msb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / (n - 1)
    msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / (sum(len(g) for g in groups) - n)
    icc = (msb - msw) / (msb + (k - 1) * msw) if (msb + (k - 1) * msw) > 0 else np.nan
    track("reliability", "ICC(1) session accuracy", f"ICC={icc:.2f}",
          f"k={k:.1f} sessions per participant", np.nan, "Section 5.2")
    print(f"  reliability ICC={icc:.2f}", flush=True)
    return icc


def main():
    icc = reliability()
    mt = pd.DataFrame(ROWS)
    mt.to_csv(os.path.join(OUT, "statistics_a3.csv"), index=False)
    print(f"\nstatistics -> {OUT}/statistics_a3.csv  ({len(mt)} rows)")


if __name__ == "__main__":
    main()
