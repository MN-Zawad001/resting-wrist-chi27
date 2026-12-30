#!/usr/bin/env python3
"""First vs last quarter of the trials within each session (Section 5.4, para 7; Table 3, rows 1 and 13).

Per participant and quarter: median bearing error (angle_regression.csv) and eight-way accuracy of the
personalized model with a prior (`correct` in gesture_kinematics.csv); Wilcoxon Q1 vs Q4 and Friedman
over the four quarters. Writes learning_quarters.csv and learning_quarters_summary.csv to
outputs/results/learning_effects: python3 learning_effects.py
"""
import _setup  # noqa: F401
import os

import numpy as np
import pandas as pd
from scipy import stats

import paths

OUT = paths.out_dir("results", "learning_effects")

meta = pd.read_pickle(os.path.join(paths.out_dir("cache"), "meta.pkl")).reset_index(drop=True)
ang = pd.read_csv(os.path.join(paths.out_dir("results", "bearing_timing_identity"), "angle_regression.csv"))
gk = pd.read_csv(os.path.join(paths.out_dir("results", "stroke_kinematics"), "gesture_kinematics.csv"))
# Participant folders carry the paper IDs, so the ID map is the identity.
key = pd.DataFrame(dict(anon=np.unique(meta["subject"]), subject=np.unique(meta["subject"])))

# angle_regression.csv has no trial column; its rows follow the cache order
assert len(ang) == len(meta)
assert (ang["subject"].values == meta["subject"].values).all()
assert (ang["session"].values == meta["session"].values).all()
assert (ang["target"].values == meta["target"].values).all()
print(f"angle_regression row-aligned with meta; median abs err = {ang.abs_err.median():.2f} deg")

d = meta[["subject", "session", "trial", "gesture_id", "guided"]].copy()
d["bearing_err"] = ang["abs_err"].values
d = d.merge(gk[["gesture_id", "correct", "dur_touch_ms", "straightness"]]
            .rename(columns={"correct": "acc_headline_blend"}), on="gesture_id", how="left")
ACC = ["acc_headline_blend"]
d = d.merge(key.rename(columns={"anon": "paper_id"}), on="subject")

# quarter by nominal trial position (72 trials per session: 0-17, 18-35, 36-53, 54-71)
d["quarter_in_session"] = d["trial"] // 18 + 1
q = d.groupby(["paper_id", "quarter_in_session"]).agg(
    n=("trial", "size"), median_bearing_err=("bearing_err", "median"),
    **{a: (a, "mean") for a in ACC}).reset_index()
q.to_csv(os.path.join(OUT, "learning_quarters.csv"), index=False)
qs = []
for m in ["median_bearing_err"] + ACC:
    w = q.pivot(index="paper_id", columns="quarter_in_session", values=m)
    diff = w[4] - w[1]
    t = stats.wilcoxon(w[1], w[4])
    fr = stats.friedmanchisquare(w[1], w[2], w[3], w[4])
    scale = 1 if m == "median_bearing_err" else 100
    qs.append(dict(comparison="within-session Q1 vs Q4 (trial 0-17 vs 54-71)", measure=m,
                   Q1_mean_over_participants=round(w[1].mean() * scale, 2),
                   Q2=round(w[2].mean() * scale, 2), Q3=round(w[3].mean() * scale, 2),
                   Q4_mean_over_participants=round(w[4].mean() * scale, 2),
                   median_diff_Q4_minus_Q1=round(diff.median() * scale, 2),
                   n_Q4_better=int((diff < 0).sum() if m == "median_bearing_err" else (diff > 0).sum()),
                   wilcoxon_W=t.statistic, wilcoxon_p=round(t.pvalue, 3),
                   friedman_chi2=round(fr.statistic, 2), friedman_p=round(fr.pvalue, 3)))
qs = pd.DataFrame(qs)
qs.to_csv(os.path.join(OUT, "learning_quarters_summary.csv"), index=False)
print(qs.to_string(index=False))
