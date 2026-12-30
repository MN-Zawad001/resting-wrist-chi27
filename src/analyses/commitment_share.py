#!/usr/bin/env python3
"""Share of two-stroke strokes with a commitment point, commitment time before lift, and prefix
accuracy (Section 5.6, para 1; Table 3, rows 15 and 16; Figure 8).

No model is fitted: reads streaming_commit.csv (bearing_timing_identity.py), early_prediction.csv
(prefix_accuracy.py) and gesture_kinematics.csv (stroke_kinematics.py). Writes
a4_commitment_proportion.csv to outputs/results/commitment_share: python3 commitment_share.py
"""
import _setup  # noqa: F401
import os

import numpy as np
import pandas as pd

import helpers as rc
import paths

C = pd.read_csv(os.path.join(paths.out_dir("results", "bearing_timing_identity"), "streaming_commit.csv"))
EP = pd.read_csv(os.path.join(paths.out_dir("results", "prefix_accuracy"), "early_prediction.csv"))
K = rc.kinematics()
two = K[~K["onestroke"]].reset_index(drop=True)
assert len(two) == len(C) and (two["subject"].values == C["subject"].values).all()

rows = []


def add(q, v, note=""):
    rows.append(dict(quantity=q, value=v, note=note))


# A stroke whose full-length prediction is wrong has no commitment point (NaN).
n = len(C)
inc = C["commit_frac"].notna()
add("two-stroke strokes in the commitment analysis", n)
add("included: correct at full length (commit point defined)", int(inc.sum()),
    f"{inc.mean()*100:.2f}% of {n}")
add("excluded: wrong at full length (no commit point; dropped from Fig. 8a)",
    int((~inc).sum()), f"{(~inc).mean()*100:.2f}% of {n}")
cf = C.loc[inc, "commit_frac"].values
subj_inc = C.loc[inc, "subject"].values
med, lo, hi = rc.pooled_median_ci(cf, subj_inc)
add("median commitment fraction, included strokes, stroke-pooled", med,
    f"participant-cluster bootstrap 95% CI [{lo:.2f}, {hi:.2f}]")

# The prefix is a fraction of the inertial window, which starts 50 ms before touch-down
# and ends with the watch record, not of the finger's down-to-lift time.
d = two.assign(commit_frac=C["commit_frac"].values)
s = d[d["commit_frac"].notna()].copy()
s["t_after_onset_ms"] = s["commit_frac"] * s["dur_ms"] - 50.0
s["t_before_lift_ms"] = s["dur_touch_ms"] - s["t_after_onset_ms"]
m, l2, h2 = rc.pooled_median_ci(s["t_before_lift_ms"].values, s["subject"].values)
add("commitment time before lift, per stroke (ms), included strokes, pooled median", m,
    f"participant-cluster bootstrap [{l2:.0f}, {h2:.0f}]")
add("included strokes committing before lift (% of all two-stroke)",
    round(float((s["t_before_lift_ms"] > 0).sum() / n * 100), 2))

per = EP.groupby(["frac", "subject"]).acc.mean().reset_index()
for f in sorted(per["frac"].unique()):
    v = per[per["frac"] == f]["acc"].values * 100
    add(f"Fig. 8b accuracy at {int(f*100)}% (mean of 16 per-participant means)",
        round(float(v.mean()), 3),
        "MiniRocket 5,000 kernels, within-participant 5-fold grouped by gesture, all 4,130 "
        "strokes")

D = pd.DataFrame(rows)
D.to_csv(os.path.join(paths.out_dir("results", "commitment_share"), "a4_commitment_proportion.csv"),
         index=False)
pd.set_option("display.width", 220, "display.max_colwidth", 120)
print(D.to_string(index=False))
