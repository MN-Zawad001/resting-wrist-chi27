#!/usr/bin/env python3
"""Rotated vs axis-aligned participants: accuracy difference, 95% CI and two one-sided tests
(Section 5.1, para 4; Table 3, row 13).

Per-participant accuracy is the mean of `correct` in gesture_kinematics.csv (stroke_kinematics.py),
cohort comes from calibration_geometry.csv (calibration_frames.py). Writes b2_tost_rotation.csv to
outputs/results/rotation_equivalence: python3 rotation_equivalence.py
"""
import _setup  # noqa: F401
import os
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.weightstats import ttost_ind
import paths
K = pd.read_csv(os.path.join(paths.out_dir("results", "stroke_kinematics"), "gesture_kinematics.csv"))
CAL = pd.read_csv(os.path.join(paths.out_dir("results", "calibration_frames"), "calibration_geometry.csv"))
acc = K.groupby("subject").correct.mean() * 100
coh = CAL.set_index("subject").cohort
rot, ali = acc[coh[coh == "rotated"].index].values, acc[coh[coh == "aligned"].index].values
print(f"n rotated {len(rot)}, aligned {len(ali)}; means {rot.mean():.2f} vs {ali.mean():.2f}; diff {rot.mean()-ali.mean():+.2f}")
rows = []
for name, uv, eqv in (("Welch", "unequal", False), ("pooled", "pooled", True)):
    d = rot.mean() - ali.mean()
    if eqv:
        sp = np.sqrt(((len(rot)-1)*rot.var(ddof=1) + (len(ali)-1)*ali.var(ddof=1)) / (len(rot)+len(ali)-2))
        se = sp*np.sqrt(1/len(rot)+1/len(ali)); df = len(rot)+len(ali)-2
    else:
        a, b = rot.var(ddof=1)/len(rot), ali.var(ddof=1)/len(ali); se = np.sqrt(a+b)
        df = (a+b)**2/(a**2/(len(rot)-1)+b**2/(len(ali)-1))
    t = stats.t.ppf(0.975, df); lo, hi = d - t*se, d + t*se
    p5 = ttost_ind(rot, ali, -5, 5, usevar=uv)[0]; p8 = ttost_ind(rot, ali, -8, 8, usevar=uv)[0]
    rows.append(dict(test=name, rotated_mean=rot.mean(), aligned_mean=ali.mean(), diff=d, ci95_lo=lo, ci95_hi=hi,
                     df=df, tost_p_bound5=p5, tost_p_bound8=p8))
out = pd.DataFrame(rows); print(out.round(4).to_string(index=False))
out.to_csv(os.path.join(paths.out_dir("results", "rotation_equivalence"), "b2_tost_rotation.csv"), index=False)

# 95% interval with the Welch standard error and 13 degrees of freedom
a, b = rot.var(ddof=1)/len(rot), ali.var(ddof=1)/len(ali); se = np.sqrt(a+b); d = rot.mean()-ali.mean()
t13 = stats.t.ppf(0.975, 13); print(f"Welch SE, df = 13: [{d-t13*se:.2f}, {d+t13*se:.2f}]")
