"""Shared pieces of the continuous-decoding analyses: estimators, folds and bootstrap intervals.

Bearing and endpoint estimators, session-grouped and leave-one-participant-out folds, and
the two aggregations used for Table 3: the stroke-pooled median with a participant-cluster
bootstrap interval, and the median of per-participant medians (Section 4.4; Appendix A,
Bearing and displacement). Imported by the analysis scripts as rc.
"""
import os

import numpy as np
import pandas as pd

import harness as ca
import paths

igp, gaf = ca.igp, ca.gaf
MMX, MMY = 285.0, 213.6          # display width and height in mm (normalized units to mm)
SEED_BOOT = 20261106
B_BOOT = 10000
LEFT = {"P03", "P15"}


def load_cache():
    X10, fdf, meta, fp = ca.load_or_build_cache()
    return X10, fdf, meta, fp


def kinematics():
    """Per-stroke touch kinematics written by stroke_kinematics.py."""
    return pd.read_csv(os.path.join(paths.out_dir("results", "stroke_kinematics"),
                                    "gesture_kinematics.csv"))


def crosswalk():
    """Participant code to paper ID; the data folders are already named by paper ID."""
    return {f"P{i:02d}": f"P{i:02d}" for i in range(1, 17)}


def paper_order(ids):
    return sorted(ids, key=lambda p: int(str(p)[1:]))


def wrap_err(pred, true):
    """Absolute wrapped angular difference in degrees."""
    return np.abs((np.asarray(pred) - np.asarray(true) + 180) % 360 - 180)


def drawn_angle_runregress(k_by_gid, gid):
    """Drawn bearing: start-to-end touch direction in normalized tablet units (no mm scaling)."""
    dx = np.array([k_by_gid["end_x"].get(g, np.nan) - k_by_gid["start_x"].get(g, np.nan)
                   for g in gid])
    dy = np.array([-(k_by_gid["end_y"].get(g, np.nan) - k_by_gid["start_y"].get(g, np.nan))
                   for g in gid])
    return np.degrees(np.arctan2(dy, dx))


def endpoint_mm(k_by_gid, gid):
    """Drawn displacement per stroke in mm, y axis pointing up."""
    dx = np.array([k_by_gid["end_x"].get(g, np.nan) - k_by_gid["start_x"].get(g, np.nan)
                   for g in gid]) * MMX
    dy = np.array([-(k_by_gid["end_y"].get(g, np.nan) - k_by_gid["start_y"].get(g, np.nan))
                   for g in gid]) * MMY
    return dx, dy


def rf_pipe(n_trees, seed=42):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return Pipeline([("s", StandardScaler()),
                     ("r", RandomForestRegressor(n_trees, random_state=seed, n_jobs=-1))])


def fit_bearing(X, ang_deg, splits, n_trees=300):
    """Bearing decoder: one forest each for sin and cos of the angle, combined with atan2."""
    ys, yc = np.sin(np.radians(ang_deg)), np.cos(np.radians(ang_deg))
    pred = np.full(len(ang_deg), np.nan)
    for tr, te in splits:
        ms = rf_pipe(n_trees).fit(X[tr], ys[tr])
        mc = rf_pipe(n_trees).fit(X[tr], yc[tr])
        pred[te] = np.degrees(np.arctan2(ms.predict(X[te]), mc.predict(X[te])))
    return pred


def fit_xy(X, dx, dy, splits, n_trees=300):
    """Endpoint decoder: one forest per axis on the feature vector."""
    px, py = np.full(len(dx), np.nan), np.full(len(dy), np.nan)
    for tr, te in splits:
        for tgt, out in ((dx, px), (dy, py)):
            m = rf_pipe(n_trees).fit(X[tr], tgt[tr])
            out[te] = m.predict(X[te])
    return px, py


def session_splits(X, sess):
    """GroupKFold by session with min(number of sessions, 8) folds, pooled over participants."""
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=min(len(np.unique(sess)), 8))
    return list(gkf.split(X, groups=sess))


def lopo_splits(subj):
    """Leave-one-participant-out folds."""
    idx = np.arange(len(subj))
    return [(idx[subj != s], idx[subj == s]) for s in sorted(np.unique(subj))]


def _groups(values, subj):
    subs = np.array(sorted(np.unique(subj)))
    return subs, [np.asarray(values)[subj == s] for s in subs]


def pooled_median_ci(values, subj, B=B_BOOT, seed=SEED_BOOT, stat=np.median):
    """Statistic over all strokes, with a 95% interval from resampling participants."""
    values = np.asarray(values, float)
    subs, g = _groups(values, subj)
    rng = np.random.default_rng(seed)
    bs = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(subs), len(subs))
        bs[b] = stat(np.concatenate([g[i] for i in pick]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(stat(values)), float(lo), float(hi)


def participant_median_ci(values, subj, B=B_BOOT, seed=SEED_BOOT, inner=np.median):
    """Median and mean of the per-participant medians, each with a participant-bootstrap 95% CI."""
    subs, g = _groups(values, subj)
    per = np.array([inner(v) for v in g])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(per), (B, len(per)))
    bmed = np.median(per[pick], axis=1)
    bmean = per[pick].mean(axis=1)
    return dict(per=dict(zip(subs, per)),
                median=float(np.median(per)),
                median_lo=float(np.percentile(bmed, 2.5)),
                median_hi=float(np.percentile(bmed, 97.5)),
                mean=float(per.mean()),
                mean_lo=float(np.percentile(bmean, 2.5)),
                mean_hi=float(np.percentile(bmean, 97.5)))


def summarize(values, subj, label, extra=None):
    """One summary row (pooled and per-participant aggregates) and the per-participant medians."""
    pm, plo, phi = pooled_median_ci(values, subj)
    pp = participant_median_ci(values, subj)
    row = dict(quantity=label, n_strokes=int(np.isfinite(values).sum()),
               n_participants=int(len(np.unique(subj))),
               pooled_median=pm, pooled_ci_lo=plo, pooled_ci_hi=phi,
               participant_median=pp["median"], participant_median_ci_lo=pp["median_lo"],
               participant_median_ci_hi=pp["median_hi"],
               participant_mean_of_medians=pp["mean"],
               participant_mean_ci_lo=pp["mean_lo"], participant_mean_ci_hi=pp["mean_hi"],
               pooled_mean=float(np.nanmean(values)))
    if extra:
        row.update(extra)
    return row, pp["per"]
