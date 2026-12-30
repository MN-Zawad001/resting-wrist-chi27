#!/usr/bin/env python3
"""Per-participant online vs frozen accuracy: sign test, spread, lowest and highest starters
(Section 5.4, para 4; Table 3, row 10; Figure 7 caption; Table A1).

Reads online_personalization_v2s_results.csv (online_personalization.py; one row per stroke and
policy) and writes online_per_participant.csv and sign_test.csv to outputs/results/online_sign_test:
python3 online_sign_test.py
"""
import _setup  # noqa: F401
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest

import paths

OUT = paths.out_dir("results", "online_sign_test")

d = pd.read_csv(os.path.join(paths.out_dir("results", "online_personalization"),
                             "online_personalization_v2s_results.csv"))
# Participant folders carry the paper IDs, so the ID map is the identity.
key = pd.DataFrame(dict(subject=np.unique(d["subject"]), paper_id=np.unique(d["subject"])))
assert (d.groupby("policy").size() == 4130).all()

acc = d.groupby(["subject", "policy"])["correct"].mean().unstack() * 100


def last_q(g, how):
    g = g.sort_values("trial_seq")
    n = len(g)
    k = n // 4 if how == "n//4" else int(np.ceil(n / 4))
    return g["correct"].iloc[-k:].mean() * 100


on = d[d.policy == "online"]
lq_floor = on.groupby("subject").apply(lambda g: last_q(g, "n//4"))
lq_ceil = on.groupby("subject").apply(lambda g: last_q(g, "ceil"))
pp = acc.join(lq_floor.rename("online_last_quarter_n//4")).join(
    lq_ceil.rename("online_last_quarter_ceil(n/4)"))
pp["gain_online_minus_static"] = pp["online"] - pp["static"]
pp["n_strokes"] = on.groupby("subject").size()
pp = pp.reset_index().merge(key, on="subject")
pp["_n"] = pp["paper_id"].str[1:].astype(int)
pp = pp.sort_values("_n").drop(columns="_n")
pp.round(2).to_csv(os.path.join(OUT, "online_per_participant.csv"), index=False)

g = pp["gain_online_minus_static"]
n_pos, n_neg, n_tie = int((g > 0).sum()), int((g < 0).sum()), int((g == 0).sum())
bt2 = binomtest(n_pos, n_pos + n_neg, 0.5, alternative="two-sided")
bt1 = binomtest(n_pos, n_pos + n_neg, 0.5, alternative="greater")
top4 = pp.nlargest(4, "static")
sign = pd.DataFrame([dict(
    comparison="online vs static (frozen), participant-level accuracy",
    n_participants=len(pp), n_online_higher=n_pos, n_static_higher=n_neg, n_ties=n_tie,
    min_gain_pts=round(g.min(), 2), max_gain_pts=round(g.max(), 2), median_gain_pts=round(g.median(), 2),
    sign_test_p_two_sided=bt2.pvalue, sign_test_p_one_sided=bt1.pvalue,
    exact_formula="2 * 0.5**16 = %.10g" % (2 * 0.5 ** 16),
    pooled_static=round(d[d.policy == "static"].correct.mean() * 100, 2),
    pooled_online=round(on.correct.mean() * 100, 2),
    pooled_scratch=round(d[d.policy == "scratch"].correct.mean() * 100, 2),
    sd_static=round(pp["static"].std(ddof=1), 2), sd_online=round(pp["online"].std(ddof=1), 2),
    lowest_static=f"{pp.loc[pp.static.idxmin(), 'paper_id']}: "
                  f"{pp.static.min():.1f} -> {pp.loc[pp.static.idxmin(), 'online']:.1f}",
    top4_static_gains="; ".join(f"{r.paper_id} {r.gain_online_minus_static:.1f}" for r in top4.itertuples()),
)])
sign.to_csv(os.path.join(OUT, "sign_test.csv"), index=False)

pd.set_option("display.width", 220)
print(pp[["paper_id", "subject", "static", "online", "scratch", "gain_online_minus_static",
          "online_last_quarter_n//4"]].round(1).to_string(index=False))
print(sign.T.to_string())
