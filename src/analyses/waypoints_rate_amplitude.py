#!/usr/bin/env python3
"""Waypoint reconstruction, sampling-rate and amplitude checks, and summary statistics of the bearing channel.

path: Section 5.2 para 3; Table 3 row 4 (4.6 mm at the first eighth to 19.7 mm at the end).
stats: Section 5.2 para 3 (mean 42 mm, median 39 mm), Section 5.6 (commitment time, peak timing).
rate: Table 3 row 1, Section 5.7, App. A (+0.3 deg at 50 Hz). amplitude: Section 5.7, App. A.
Reads the raw data folder and results of bearing_timing_identity and stroke_kinematics; writes
four CSVs to results/waypoints_rate_amplitude/. Run: python3 waypoints_rate_amplitude.py [stats|amplitude|rate|path]
"""

import _setup  # noqa: F401
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

import paths
import harness as ca

gaf, igp = ca.gaf, ca.igp
ADV = paths.out_dir("results", "waypoints_rate_amplitude")
MMX, MMY = 285.0, 213.6


def load_segments():
    """IMU segment, drawn bearing and eight touch waypoints (mm from the leg start) per validated stroke."""
    pairs, _c, _m = gaf.load_multi(igp.DATA_DIR)
    segs, rows = [], []
    for m in pairs:
        cal, sdf, tdf = m["cal"], m["sensor"], m["touch"]
        subj = m["subject"]
        val = gaf.validate_session(cal, sdf, tdf, m, subj)
        sess = str(sdf["session_id"].iloc[0])[:8]
        for r in val[val["keep"]].itertuples():
            tt = tdf[tdf["trial_index"] == r.trial].sort_values(
                "timestamp_ms").reset_index(drop=True)
            si = gaf.leg_split_index(cal, tt, r.from_lbl)
            leg = tt.iloc[si:].reset_index(drop=True)
            st = sdf[sdf["trial_index"] == r.trial]
            st = st[st["timestamp_ms"] >= r.split_ts - 50].reset_index(drop=True)
            if len(leg) < 4 or len(st) < 6:
                continue
            lx = leg["normalized_x"].values * MMX
            ly = -leg["normalized_y"].values * MMY
            ang = np.degrees(np.arctan2(ly[-1] - ly[0], lx[-1] - lx[0]))
            segs.append(st)
            rows.append(dict(subject=subj, session=sess,
                             drawn_ang=ang,
                             wx=[float(np.interp(f, np.linspace(0, 1, len(lx)),
                                                 lx - lx[0])) for f in
                                 np.linspace(1 / 8, 1, 8)],
                             wy=[float(np.interp(f, np.linspace(0, 1, len(ly)),
                                                 ly - ly[0])) for f in
                                 np.linspace(1 / 8, 1, 8)]))
    return segs, pd.DataFrame(rows)


def ang_err(pred, true):
    return np.abs((pred - true + 180) % 360 - 180)


def fit_angle(F, ys, yc, groups):
    """Out-of-fold bearing from sin and cos random-forest regressors, five session-grouped folds."""
    pred = np.full(len(ys), np.nan)
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(F, groups=groups):
        ms = Pipeline([("s", StandardScaler()),
                       ("r", RandomForestRegressor(300, random_state=42,
                                                   n_jobs=-1))]).fit(F[tr], ys[tr])
        mc = Pipeline([("s", StandardScaler()),
                       ("r", RandomForestRegressor(300, random_state=42,
                                                   n_jobs=-1))]).fit(F[tr], yc[tr])
        pred[te] = np.degrees(np.arctan2(ms.predict(F[te]), mc.predict(F[te])))
    return pred


def run_rate(segs, meta):
    """Bearing error after decimating the IMU segments from 100 Hz to 50, 25 and 12.5 Hz."""
    ys = np.sin(np.radians(meta["drawn_ang"]))
    yc = np.cos(np.radians(meta["drawn_ang"]))
    groups = meta["session"].values
    rows = []
    for rate, stride in [(100, 1), (50, 2), (25, 4), (12.5, 8)]:
        feats = [gaf.extract_gesture_features(s.iloc[::stride])
                 if len(s.iloc[::stride]) >= 3 else gaf.extract_gesture_features(s)
                 for s in segs]
        F = pd.DataFrame(feats).replace([np.inf, -np.inf], 0).fillna(0).values
        pred = fit_angle(F, ys.values, yc.values, groups)
        err = ang_err(pred, meta["drawn_ang"].values)
        per = pd.DataFrame(dict(session=groups, err=err)).groupby("session")["err"].median()
        rows.append(dict(rate=rate, median_err=float(np.median(err)),
                         within30=float(np.mean(err <= 30) * 100),
                         sess_mean_median=float(per.mean()),
                         sess_lo=float(per.quantile(0.025)),
                         sess_hi=float(per.quantile(0.975))))
        print(f"  rate {rate:5g} Hz: median {rows[-1]['median_err']:.1f}°, "
              f"<=30° {rows[-1]['within30']:.0f}%", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(ADV, "rate.csv"), index=False)


def run_path(segs, meta):
    """Out-of-fold error at each of the eight waypoints (one forest per waypoint and axis)."""
    feats = [gaf.extract_gesture_features(s) for s in segs]
    F = pd.DataFrame(feats).replace([np.inf, -np.inf], 0).fillna(0).values
    groups = meta["session"].values
    W = np.array(meta["wx"].tolist())
    H = np.array(meta["wy"].tolist())
    errs = np.full((len(meta), 8), np.nan)
    gkf = GroupKFold(n_splits=5)
    for k in range(8):
        px = np.full(len(meta), np.nan); py = np.full(len(meta), np.nan)
        for tr, te in gkf.split(F, groups=groups):
            mx = Pipeline([("s", StandardScaler()),
                           ("r", RandomForestRegressor(150, random_state=42,
                                                       n_jobs=-1))]).fit(F[tr], W[tr, k])
            my = Pipeline([("s", StandardScaler()),
                           ("r", RandomForestRegressor(150, random_state=42,
                                                       n_jobs=-1))]).fit(F[tr], H[tr, k])
            px[te] = mx.predict(F[te]); py[te] = my.predict(F[te])
        errs[:, k] = np.hypot(px - W[:, k], py - H[:, k])
        print(f"  waypoint {k+1}/8 median err {np.nanmedian(errs[:, k]):.1f} mm",
              flush=True)
    out = pd.DataFrame(errs, columns=[f"wp{k+1}" for k in range(8)])
    out["session"] = groups
    out.to_csv(os.path.join(ADV, "path.csv"), index=False)


def run_stats():
    """Summary values of the bearing errors, stroke kinematics and commitment points."""
    d = pd.read_csv(paths.out_file("results", "bearing_timing_identity", "angle_regression.csv"))
    k = pd.read_csv(paths.out_file("results", "stroke_kinematics", "gesture_kinematics.csv"))
    com = pd.read_csv(paths.out_file("results", "bearing_timing_identity",
                                     "streaming_commit.csv"))["commit_frac"].dropna()
    rows = [
        ("bearing_median_deg", float(d["abs_err"].median())),
        ("bearing_mean_deg", float(d["abs_err"].mean())),
        ("within30_pct", float((d["abs_err"] <= 30).mean() * 100)),
        ("within45_pct", float((d["abs_err"] <= 45).mean() * 100)),
        ("stroke_disp_median_mm", float(k["disp_mm"].median())),
        ("stroke_disp_mean_mm", float(k["disp_mm"].mean())),
        ("stroke_dur_median_ms", float(k["dur_ms"].median())),
        ("commit_median_frac", float(com.median())),
        ("settled_by_20pct", float((com <= 0.2).mean() * 100)),
        ("settled_by_30pct", float((com <= 0.3).mean() * 100)),
        ("settled_by_50pct", float((com <= 0.5).mean() * 100)),
        ("peak_speed_frac_median", float(k["peak_gyro_frac"].median())),
    ]
    pd.DataFrame(rows, columns=["stat", "value"]).to_csv(
        os.path.join(ADV, "stats.csv"), index=False)
    for s, v in rows:
        print(f"  {s}: {v:.2f}", flush=True)


def run_amplitude(segs, meta):
    """Median bearing error by amplitude quartile within each target direction."""
    d = pd.read_csv(paths.out_file("results", "bearing_timing_identity", "angle_regression.csv"))
    amp = np.hypot(np.array(meta["wx"].tolist())[:, -1],
                   np.array(meta["wy"].tolist())[:, -1])
    if len(d) != len(meta):
        print(f"  ! angle rows {len(d)} vs meta {len(meta)}; using min")
    n = min(len(d), len(meta))
    df = pd.DataFrame(dict(err=d["abs_err"].values[:n], amp=amp[:n],
                           target=d["target"].values[:n]))
    out = []
    for tgt, g in df.groupby("target"):
        g = g.copy()
        g["q"] = pd.qcut(g["amp"], 4, labels=[1, 2, 3, 4])
        for q, gg in g.groupby("q", observed=True):
            out.append(dict(target=tgt, quartile=int(q),
                            amp_median=gg["amp"].median(),
                            err_median=gg["err"].median(), n=len(gg)))
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(ADV, "amplitude.csv"), index=False)
    pool = res.groupby("quartile").apply(
        lambda g: pd.Series(dict(amp=g["amp_median"].median(),
                                 err=g["err_median"].median())))
    print("  amplitude quartiles (pooled medians):")
    print(pool.round(1).to_string(), flush=True)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    segs, meta = load_segments()
    print(f"loaded {len(segs)} strokes", flush=True)
    if which in ("all", "stats"):
        run_stats()
    if which in ("all", "amplitude"):
        run_amplitude(segs, meta)
    if which in ("all", "rate"):
        run_rate(segs, meta)
    if which in ("all", "path"):
        run_path(segs, meta)
    print("done.", flush=True)


if __name__ == "__main__":
    main()
