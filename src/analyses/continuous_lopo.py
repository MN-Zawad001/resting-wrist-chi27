#!/usr/bin/env python3
"""Bearing and endpoint error for an unseen participant (leave one participant out), compared with
session-grouped folds (Section 5.2, para 2; Table 3, rows 1, 2 and 6; Appendix A).

Same forests, features and targets as continuous_decoders.py; only the folds change (16 folds).
Reads the cache, gesture_kinematics.csv and a1_continuous_predictions.csv; writes a2_lopo_*.csv to
outputs/results/continuous_lopo: python3 continuous_lopo.py
"""
import _setup  # noqa: F401
import os
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score

import helpers as rc
import paths

OUT = paths.out_dir("results", "continuous_lopo")
T0 = time.time()
X10, fdf, meta, fp = rc.load_cache()
k = rc.kinematics()
assert (k["gesture_id"].values == fdf["gesture_id"].values).all()
kg = k.set_index("gesture_id")
gid = fdf["gesture_id"].values
subj = fdf["subject"].values
sess = fdf["session"].values
X, _ = rc.igp.xy(fdf)
ang = rc.drawn_angle_runregress(kg, gid)
dx, dy = rc.endpoint_mm(kg, gid)

lopo = rc.lopo_splits(subj)
pred_b = rc.fit_bearing(X, ang, lopo)
err_b = rc.wrap_err(pred_b, ang)
print(f"[{time.time()-T0:.0f}s] LOPO bearing median {np.median(err_b):.2f}", flush=True)
px, py = rc.fit_xy(X, dx, dy, lopo)
err_e = np.hypot(px - dx, py - dy)
print(f"[{time.time()-T0:.0f}s] LOPO endpoint median {np.median(err_e):.2f}", flush=True)

CW = rc.crosswalk()
P = pd.DataFrame(dict(gesture_id=gid, subject=subj, paper_id=[CW[s] for s in subj],
                      session=sess, drawn_ang_runregress=ang, pred_ang_lopo=pred_b,
                      err_ang_lopo=err_b, dx_mm=dx, dy_mm=dy, px_lopo=px, py_lopo=py,
                      err_end_lopo=err_e))
P.to_csv(os.path.join(OUT, "a2_lopo_predictions.csv"), index=False)

A1PATH = os.path.join(paths.out_dir("results", "continuous_decoders"), "a1_continuous_predictions.csv")
A1 = pd.read_csv(A1PATH)
assert (A1["gesture_id"].values == gid).all()

rows, per = [], {}
for proto, eb, ee, pxx, pyy in [
        ("session-grouped (paper)", A1["err_ang_rf"].values, A1["err_end_rf"].values,
         A1["px_rf"].values, A1["py_rf"].values),
        ("leave-one-participant-out", err_b, err_e, px, py)]:
    r, pb = rc.summarize(eb, subj, "bearing error (deg)",
                         dict(protocol=proto, pooled_mean_note="mean abs error"))
    r["within_22_5_pct"] = float((eb <= 22.5).mean() * 100)
    rows.append(r)
    r, pe = rc.summarize(ee, subj, "endpoint error (mm)", dict(protocol=proto))
    r["r2_x"], r["r2_y"] = r2_score(dx, pxx), r2_score(dy, pyy)
    rows.append(r)
    per[proto] = (pb, pe)
S = pd.DataFrame(rows)
S.to_csv(os.path.join(OUT, "a2_lopo_summary.csv"), index=False)

pr = []
sgp, lp = per["session-grouped (paper)"], per["leave-one-participant-out"]
for s in sorted(np.unique(subj)):
    pr.append(dict(paper_id=CW[s], subject_folder=s,
                   bearing_med_session=sgp[0][s], bearing_med_lopo=lp[0][s],
                   bearing_gain_deg=lp[0][s] - sgp[0][s],
                   endpoint_med_session=sgp[1][s], endpoint_med_lopo=lp[1][s],
                   endpoint_gain_mm=lp[1][s] - sgp[1][s]))
PR = pd.DataFrame(pr)
PR = PR.set_index("paper_id").loc[rc.paper_order(PR["paper_id"])].reset_index()

tests = []
for q in ("bearing_gain_deg", "endpoint_gain_mm"):
    g = PR[q].values
    n_impr = int((g > 0).sum())            # positive gain: the session-grouped folds do better
    w = stats.wilcoxon(g)
    sign_p = stats.binomtest(n_impr, int((g != 0).sum()), 0.5).pvalue
    rng = np.random.default_rng(rc.SEED_BOOT)
    bmed = np.median(g[rng.integers(0, 16, (rc.B_BOOT, 16))], 1)
    tests.append(dict(quantity=q, n_participants_better_with_own_sessions=n_impr,
                      median_gain=float(np.median(g)),
                      median_gain_ci_lo=float(np.percentile(bmed, 2.5)),
                      median_gain_ci_hi=float(np.percentile(bmed, 97.5)),
                      mean_gain=float(g.mean()), wilcoxon_W=float(w.statistic),
                      wilcoxon_p=float(w.pvalue), sign_test_p_two_sided=float(sign_p)))
TT = pd.DataFrame(tests)
PR.to_csv(os.path.join(OUT, "a2_lopo_per_participant.csv"), index=False)
TT.to_csv(os.path.join(OUT, "a2_lopo_gain_tests.csv"), index=False)

pd.set_option("display.width", 250)
print(S[["protocol", "quantity", "n_strokes", "pooled_median", "pooled_ci_lo", "pooled_ci_hi",
         "participant_median", "participant_median_ci_lo", "participant_median_ci_hi",
         "participant_mean_of_medians", "pooled_mean"]].round(2).to_string(index=False))
print(S[["protocol", "quantity", "r2_x", "r2_y", "within_22_5_pct"]].round(3).to_string(index=False))
print(PR.round(2).to_string(index=False))
print(TT.round(4).to_string(index=False))
print(f"[{time.time()-T0:.0f}s] done", flush=True)
