#!/usr/bin/env python3
"""Eight-way accuracy of the personalized CNN by target-pair type (Section 4.3, para 4; Section 6.1; Table 3, row 13).

Near-named pairs are the 56 ordered grid pairs whose nominal bearing is a named direction; off-axis pairs
are the 16 knight-move pairs, 18.4 deg from the nearest diagonal. No model is fitted: reads the
out-of-fold predictions and gesture_kinematics.csv; writes opt_eightway_by_pair_type*.csv to
outputs/results/pair_type_accuracy: python3 pair_type_accuracy.py
"""
import _setup  # noqa: F401
import os

import numpy as np
import pandas as pd
from scipy import stats

import helpers as rc
import paths

OUT = paths.out_dir("results", "pair_type_accuracy")
K = rc.kinematics()
meta = pd.read_pickle(os.path.join(paths.out_dir("cache"), "meta.pkl"))
assert (K["gesture_id"].values == meta["gesture_id"].values).all()
CW = rc.crosswalk()
POS = {"Top Left": (0, 0), "Top Center": (0, 1), "Top Right": (0, 2),
       "Middle Left": (1, 0), "Center": (1, 1), "Middle Right": (1, 2),
       "Bottom Left": (2, 0), "Bottom Center": (2, 1), "Bottom Right": (2, 2)}
off = []
for a, b in zip(K["from_dot"], K["to_dot"]):
    dr, dc = abs(POS[a][0] - POS[b][0]), abs(POS[a][1] - POS[b][1])
    off.append((dr, dc) in ((1, 2), (2, 1)))
K["pair_type"] = np.where(off, "off-axis (16 pairs)", "near-named (56 pairs)")
pairs = K.groupby("pair_type").apply(lambda g: len(set(zip(g.from_dot, g.to_dot))))
print("distinct ordered pairs per type:", pairs.to_dict())
print("strokes per type:", K["pair_type"].value_counts().to_dict())

rows, prow = [], []


def add_acc(label, correct, subj_arr, typ_arr, typecol, extra=""):
    df = pd.DataFrame(dict(c=correct.astype(float), s=subj_arr, t=typ_arr))
    for t, g in [("all", df)] + list(df.groupby("t")):
        per = g.groupby("s")["c"].mean() * 100
        lo, hi = np.percentile(per.values[np.random.default_rng(rc.SEED_BOOT).integers(
            0, len(per), (rc.B_BOOT, len(per)))].mean(1), [2.5, 97.5])
        rows.append(dict(result=label, split=typecol, group=t, n_strokes=len(g),
                         participant_mean=per.mean(), participant_mean_ci_lo=lo,
                         participant_mean_ci_hi=hi, stroke_pooled=g["c"].mean() * 100,
                         note=extra))
        if t != "all":
            for s, v in per.items():
                prow.append(dict(result=label, split=typecol, group=t, paper_id=CW[s], value=v))
    # paired difference between the two types, participant level
    per2 = df.groupby(["s", "t"])["c"].mean().unstack() * 100
    if per2.shape[1] == 2:
        d = per2.iloc[:, 1] - per2.iloc[:, 0]
        w = stats.wilcoxon(d)
        rows.append(dict(result=label, split=typecol, group=f"diff {per2.columns[1]} - "
                         f"{per2.columns[0]}", n_strokes=None, participant_mean=d.mean(),
                         stroke_pooled=None,
                         note=f"Wilcoxon p = {w.pvalue:.2g}; {int((d < 0).sum())}/16 lower"))


for label, fn, ex in [
        ("Table 2 personalized CNN (80.0)", "a3-incept__InceptionTime__within.npz",
         "InceptionTime 5-seed ensemble, within-participant 5-fold grouped by gesture")]:
    z = np.load(os.path.join(paths.out_dir("predictions"), fn), allow_pickle=True)
    ri = z["row_idx"].astype(int)
    c = z["y_true"] == z["y_pred"]
    for col in ("pair_type",):
        add_acc(label, c, K["subject"].values[ri], K[col].values[ri], col, ex)

D = pd.DataFrame(rows)
D.to_csv(os.path.join(OUT, "opt_eightway_by_pair_type.csv"), index=False)
pd.DataFrame(prow).to_csv(os.path.join(OUT, "opt_eightway_by_pair_type_per_participant.csv"),
                          index=False)
pd.set_option("display.width", 260, "display.max_colwidth", 60)
print(D.drop(columns=["note"]).round(2).to_string(index=False))
