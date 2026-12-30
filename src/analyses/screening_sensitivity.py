#!/usr/bin/env python3
"""Personalized feature-model accuracy with and without the second screening stage (Section 4.4, para 2).

Extra trees with SMOTE in within-participant folds (igp.eval_within), on the screened cache and on
all first-stage strokes with the exclusion list switched off in memory; Wilcoxon over participants.
Writes b1_screening_summary.csv and b1_screening_per_participant.csv to
outputs/results/screening_sensitivity: python3 screening_sensitivity.py
"""
import _setup  # noqa: F401
import os, time
import numpy as np, pandas as pd
from scipy import stats
import helpers as rc
import paths
igp, gaf = rc.igp, rc.gaf
OUT = paths.out_dir("results", "screening_sensitivity")
t0 = time.time()
X10, fdf_s, meta_s, fp = rc.load_cache()
print(f"screened cache: {len(fdf_s)} strokes", flush=True)
per_s, _ = igp.eval_within(fdf_s, "Extra Trees")
print(f"[{time.time()-t0:5.0f}s] screened mean {np.mean(list(per_s.values()))*100:.2f}%", flush=True)

gaf._load_exclusions = lambda d: d          # second stage off, in memory only
gaf.EXCLUSIONS = set()
segments, meta_u = igp.load_validated_segments(igp.DATA_DIR)
print(f"[{time.time()-t0:5.0f}s] unscreened: {len(meta_u)} strokes", flush=True)
fdf_u = igp.build_features(segments, meta_u, mirror=True, shape=True, physics=True)
per_u, _ = igp.eval_within(fdf_u, "Extra Trees")
subj = sorted(per_s, key=lambda p: int(p[1:]))
s = np.array([per_s[k] for k in subj]) * 100; u = np.array([per_u[k] for k in subj]) * 100
w = stats.wilcoxon(u, s)
n_s = fdf_s.groupby("subject").size(); n_u = fdf_u.groupby("subject").size()
pd.DataFrame(dict(subject=subj, n_screened=[n_s[k] for k in subj], n_unscreened=[n_u[k] for k in subj],
                  acc_screened=s, acc_unscreened=u, diff=u - s)).to_csv(os.path.join(OUT, "b1_screening_per_participant.csv"), index=False)
summ = dict(n_screened=len(fdf_s), n_unscreened=len(fdf_u), mean_screened=s.mean(), mean_unscreened=u.mean(),
            diff=u.mean() - s.mean(), wilcoxon_W=w.statistic, wilcoxon_p=w.pvalue,
            n_lower=int((u < s).sum()), n_higher=int((u > s).sum()))
pd.DataFrame([summ]).to_csv(os.path.join(OUT, "b1_screening_summary.csv"), index=False)
print(pd.Series(summ).round(4).to_string()); print(f"done in {time.time()-t0:.0f}s")
