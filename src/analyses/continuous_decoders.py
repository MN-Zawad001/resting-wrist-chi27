#!/usr/bin/env python3
"""Continuous decoders: learned bearing, endpoint and waypoints, and the geometry-only bearing.

Supports Section 5.2; Table 2, geometry row; Table 3, rows 1, 2, 4 and 7; Figure 6.
Reads the feature cache, gesture_kinematics.csv and the raw sessions (waypoint targets).
Writes a1_continuous_predictions.csv (one row per stroke) and continuous_summary.csv
(summary values) to outputs/results/continuous_decoders: python3 continuous_decoders.py
"""
import _setup  # noqa: F401
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

import helpers as rc
import paths

T0 = time.time()
SEC = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
OUT = paths.out_dir("results", "continuous_decoders")


def quantize(ang):
    """Eight-way sector of each bearing, as in the engine's direction8."""
    return np.array([SEC[int(((a % 360) + 22.5) // 45) % 8] for a in np.asarray(ang)])


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


X10, fdf, meta, fp = rc.load_cache()
k = rc.kinematics()
assert (k["gesture_id"].values == fdf["gesture_id"].values).all()
kg = k.set_index("gesture_id")
gid = fdf["gesture_id"].values
subj = fdf["subject"].values
sess = fdf["session"].values
X, cols = rc.igp.xy(fdf)
log(f"cache {fp}: {X.shape[0]} strokes x {X.shape[1]} features")

# Fitted predictions are stored here so a rerun skips the forest fits.
STAGE = paths.out_dir("cache", "continuous_decoders")


def staged(name, fn):
    p = os.path.join(STAGE, name + ".npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        return tuple(z[f"a{i}"] for i in range(len(z.files)))
    out = fn()
    np.savez_compressed(p, **{f"a{i}": v for i, v in enumerate(out)})
    return out


ang = rc.drawn_angle_runregress(kg, gid)
assert np.isfinite(ang).all()
splits_sess = rc.session_splits(X, sess)
(pred_b,) = staged("bearing", lambda: (rc.fit_bearing(X, ang, splits_sess),))
err_b = rc.wrap_err(pred_b, ang)
log(f"bearing: median {np.median(err_b):.3f}, mean {err_b.mean():.3f}")

dx, dy = rc.endpoint_mm(kg, gid)
assert np.isfinite(dx).all() and np.isfinite(dy).all()
px, py = staged("endpoint", lambda: rc.fit_xy(X, dx, dy, splits_sess))
err_e = np.hypot(px - dx, py - dy)
r2x, r2y = r2_score(dx, px), r2_score(dy, py)
log(f"endpoint: median {np.median(err_e):.3f} mm, R2 {r2x:.3f}/{r2y:.3f}, "
    f"median drawn length {np.median(np.hypot(dx, dy)):.2f} mm")

# Waypoint targets come from the touch path of the analyzed leg. Rows are put in
# cache order because the forest bootstraps depend on row order.
pairs, _c, _m = rc.gaf.load_multi(rc.igp.DATA_DIR)
segs, wrows = [], []
for m in pairs:
    cal, sdf, tdf = m["cal"], m["sensor"], m["touch"]
    name = m["subject"]
    val = rc.gaf.validate_session(cal, sdf, tdf, m, m["subject"])
    s8 = str(sdf["session_id"].iloc[0])[:8]
    for r in val[val["keep"]].itertuples():
        tt = tdf[tdf["trial_index"] == r.trial].sort_values("timestamp_ms").reset_index(drop=True)
        si = rc.gaf.leg_split_index(cal, tt, r.from_lbl)
        leg = tt.iloc[si:].reset_index(drop=True)
        st = sdf[sdf["trial_index"] == r.trial]
        st = st[st["timestamp_ms"] >= r.split_ts - 50].reset_index(drop=True)
        if len(leg) < 4 or len(st) < 6:
            continue
        lx = leg["normalized_x"].values * rc.MMX
        ly = -leg["normalized_y"].values * rc.MMY
        segs.append(st)
        wrows.append(dict(key=f"{name}|{s8}|{r.trial}", session=s8,
                          wx=[float(np.interp(f, np.linspace(0, 1, len(lx)), lx - lx[0]))
                              for f in np.linspace(1 / 8, 1, 8)],
                          wy=[float(np.interp(f, np.linspace(0, 1, len(ly)), ly - ly[0]))
                              for f in np.linspace(1 / 8, 1, 8)]))
wmeta = pd.DataFrame(wrows)
pos = {g: i for i, g in enumerate(gid)}
order = np.argsort([pos[g] for g in wmeta["key"]], kind="stable")
wmeta = wmeta.iloc[order].reset_index(drop=True)
segs = [segs[i] for i in order]
widx = np.array([pos[g] for g in wmeta["key"]])
log(f"waypoint strokes: {len(segs)}")
F = pd.DataFrame([rc.gaf.extract_gesture_features(s) for s in segs]
                 ).replace([np.inf, -np.inf], 0).fillna(0).values
from sklearn.model_selection import GroupKFold  # noqa: E402
wgroups = wmeta["session"].values
WX, WY = np.array(wmeta["wx"].tolist()), np.array(wmeta["wy"].tolist())


def _fit_wp():
    wpx, wpy = np.full(WX.shape, np.nan), np.full(WY.shape, np.nan)
    gkf = GroupKFold(n_splits=5)
    for kk in range(8):
        for tr, te in gkf.split(F, groups=wgroups):
            wpx[te, kk] = rc.rf_pipe(150).fit(F[tr], WX[tr, kk]).predict(F[te])
            wpy[te, kk] = rc.rf_pipe(150).fit(F[tr], WY[tr, kk]).predict(F[te])
        log(f"  waypoint {kk+1}/8")
    return wpx, wpy


WPX, WPY = staged("waypoints", _fit_wp)
werr = np.hypot(WPX - WX, WPY - WY)
log(f"waypoints: medians {np.round(np.median(werr, 0), 2).tolist()}")

# Geometry-only bearing: sign and offset per participant, fitted on that
# participant's other sessions.
gy = fdf["gyro_y_netrot"].values.astype(float)
gz = fdf["gyro_z_netrot"].values.astype(float)
psi = np.degrees(np.arctan2(gz, gy))


def circ_mean(a_deg):
    r = np.radians(a_deg)
    return np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())), \
        float(np.hypot(np.sin(r).mean(), np.cos(r).mean()))


def geo_bearing(ref, variant="circmean"):
    """Leave one session out within each participant; two parameters, sign and offset."""
    out = np.full(len(ref), np.nan)
    for s in np.unique(subj):
        ms = subj == s
        for se in np.unique(sess[ms]):
            te = ms & (sess == se)
            tr = ms & (sess != se)
            best = None
            for sign in (+1, -1):
                res = ref[tr] - sign * psi[tr]
                if variant == "circmean":
                    phi, R = circ_mean(res)
                    score = R
                else:
                    grid = np.arange(-180, 180, 0.5)
                    meds = [np.median(rc.wrap_err(sign * psi[tr] + g, ref[tr])) for g in grid]
                    phi, score = grid[int(np.argmin(meds))], -min(meds)
                if best is None or score > best[0]:
                    best = (score, sign, phi)
            _, sign, phi = best
            out[te] = (sign * psi[te] + phi + 180) % 360 - 180
    return out


geo_b = geo_bearing(ang, "circmean")
geo_err = rc.wrap_err(geo_b, ang)
log(f"geometry bearing: median {np.median(geo_err):.2f}")

CW = rc.crosswalk()
P = pd.DataFrame(dict(
    gesture_id=gid, subject=subj, paper_id=[CW[s] for s in subj], session=sess,
    onestroke=fdf["onestroke"].values, target=fdf["target"].values,
    from_dot=k["from_dot"].values, to_dot=k["to_dot"].values,
    drawn_ang_runregress=ang,
    pred_ang_rf=pred_b, err_ang_rf=err_b,
    pred_ang_geo=geo_b, err_ang_geo=geo_err,
    dx_mm=dx, dy_mm=dy, px_rf=px, py_rf=py, err_end_rf=err_e))
for kk in range(8):
    col = np.full(len(P), np.nan)
    col[widx] = werr[:, kk]
    P[f"err_wp{kk+1}"] = col
P["qacc_rf"] = (quantize(pred_b) == P["target"].values)
P["qacc_geo"] = (quantize(geo_b) == P["target"].values)
P.to_csv(os.path.join(OUT, "a1_continuous_predictions.csv"), index=False)

rows = []


def rep(sec, what, value, note=""):
    rows.append(dict(section=sec, quantity=what, value=round(value, 4), note=note))


rep('Sec 5.2/abstract', 'median angular error, learned (deg), stroke-pooled', float(np.median(err_b)))
pm, plo, phi = rc.pooled_median_ci(err_b, subj)
rep('Sec 5.2', '  CI low (participant-cluster bootstrap)', plo)
rep('Sec 5.2', '  CI high', phi)
rep('Sec 5.2', 'mean angular error, learned (deg)', float(err_b.mean()))
rep('Sec 5.2', 'within 22.5 deg, learned (%)', float((err_b <= 22.5).mean() * 100))
rep('Sec 5.2', 'quantized accuracy, learned bearing (%), pooled', float(P['qacc_rf'].mean() * 100), 'quantized prediction vs direction8 target')
rep('Sec 5.2/abstract', 'median endpoint error (mm), stroke-pooled', float(np.median(err_e)))
rep('Sec 5.2', 'endpoint R2 horizontal', float(r2x))
rep('Sec 5.2', 'endpoint R2 vertical', float(r2y))
rep('Sec 5.2', 'waypoint 1 error (mm), pooled', float(np.median(werr[:, 0])))
rep('Sec 5.2', 'waypoint 8 error (mm), pooled', float(np.median(werr[:, 7])))
wm, wlo, whi = rc.pooled_median_ci(werr[:, 7], subj[widx])
rep('Sec 5.2', '  CI low (participant-cluster bootstrap)', wlo)
rep('Sec 5.2', '  CI high', whi)
gm, glo, ghi = rc.pooled_median_ci(geo_err, subj)
rep('Sec 5.2', 'geometry-only median angular error (deg)', gm, 'circular-mean offset, normalized-frame reference')
rep('Sec 5.2', '  CI low', glo)
rep('Sec 5.2', '  CI high', ghi)
rep('Sec 5.2', 'geometry-only within 22.5 deg (%)', float((geo_err <= 22.5).mean() * 100))
perq = P.groupby("subject")["qacc_geo"].mean() * 100
from scipy import stats  # noqa: E402
h = stats.t.ppf(0.975, 15) * perq.std(ddof=1) / 4
qm, qlo, qhi = rc.pooled_median_ci(P["qacc_geo"].values.astype(float) * 100, subj, stat=np.mean)
rep('Sec 5.2/Table 2', 'geometry-only quantized accuracy (%), stroke-pooled', qm, f'participant mean {perq.mean():.2f} (t-CI [{perq.mean() - h:.1f}, {perq.mean() + h:.1f}])')
rep('Sec 5.2', '  CI low (participant-cluster bootstrap)', qlo)
rep('Sec 5.2', '  CI high', qhi)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "continuous_summary.csv"), index=False)
print(pd.DataFrame(rows).to_string(index=False))
log("done")
