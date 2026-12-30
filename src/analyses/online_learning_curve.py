#!/usr/bin/env python3
"""Online and frozen accuracy by stroke position in each participant's replay (Section 5.4, para 7; Table 3, row 10).

Reads online_personalization_v2s_results.csv (online_personalization.py) and writes online_learning_curve.csv
to outputs/results/online_learning_curve, or to the path given: python3 online_learning_curve.py [OUT_CSV]
"""
import _setup  # noqa: F401
import os
import sys

import pandas as pd

import paths

src = os.path.join(paths.out_dir("results", "online_personalization"), "online_personalization_v2s_results.csv")
d = pd.read_csv(src)
d = d[d.policy.isin(["static", "online"])]
bins = [(0, 20), (20, 40), (40, 72), (72, 144), (144, 216), (216, 10**6)]
rows = []
for pol, g in d.groupby("policy"):
    for lo, hi in bins:
        s = g[(g.trial_seq >= lo) & (g.trial_seq < hi)]
        per = s.groupby("subject").correct.mean() * 100
        rows.append(dict(policy=pol, strokes=f"{lo+1}-{hi if hi < 10**6 else 'end'}",
                         n_participants=per.size, participant_mean=round(per.mean(), 1),
                         pooled=round(s.correct.mean() * 100, 1)))
r = pd.DataFrame(rows)
r.to_csv(sys.argv[1] if len(sys.argv) > 1 else
         os.path.join(paths.out_dir("results", "online_learning_curve"), "online_learning_curve.csv"),
         index=False)
print(r.to_string(index=False))
