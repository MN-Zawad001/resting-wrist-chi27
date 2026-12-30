#!/usr/bin/env python3
"""Learned bearing decoder, commitment point and wearer identification from one stroke.

regress: Section 5.2 (paras 2 and 4), Table 3 row 1, Fig. 6 (median 18.6 deg, 29/68/82% within
10/30/45 deg, 57.3% within 22.5 deg) and Section 5.3 (horizontal coupling r = +0.52).
streaming: Section 5.6, Table 3 row 15, Fig. 8a. biometric: Section 5.5, Table 3 row 17 (86.9%).
Reads the feature and tensor cache and results/stroke_kinematics/gesture_kinematics.csv;
writes results/bearing_timing_identity/. Run: python3 bearing_timing_identity.py [regress|streaming|biometric]
"""

import _setup  # noqa: F401
import os
import sys

import numpy as np
import pandas as pd

import paths
import harness as ca

igp = ca.igp
OUT = paths.out_dir("results", "bearing_timing_identity")


def _kin():
    """Kinematics table indexed by gesture_id, with the drawn touch bearing in degrees."""
    k = pd.read_csv(paths.out_file("results", "stroke_kinematics", "gesture_kinematics.csv"))
    k["dx"] = (k["end_x"] - k["start_x"])
    # screen y grows downward; flip so that up is positive
    k["dy"] = -(k["end_y"] - k["start_y"])
    k["drawn_ang"] = np.degrees(np.arctan2(k["dy"], k["dx"]))
    return k.set_index("gesture_id")


def run_regress():
    """Predict the drawn bearing from IMU features (sin and cos regressors), plus wrist coupling."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import GroupKFold
    X10, fdf, meta, fp = ca.load_or_build_cache()
    k = _kin()
    gid = fdf["gesture_id"].values
    ang = np.array([k["drawn_ang"].get(g, np.nan) for g in gid])
    ok = np.isfinite(ang)
    X, _ = igp.xy(fdf)
    X, ang, sess, subj, tgt = X[ok], ang[ok], fdf["session"].values[ok], \
        fdf["subject"].values[ok], fdf["target"].values[ok]
    ys, yc = np.sin(np.radians(ang)), np.cos(np.radians(ang))
    # folds are grouped by session, so no session is in both training and test data
    groups = sess
    n_splits = len(np.unique(groups))
    pred = np.full(len(ang), np.nan)
    gkf = GroupKFold(n_splits=min(n_splits, 8))
    for tr, te in gkf.split(X, groups=groups):
        ms = Pipeline([("s", StandardScaler()),
                       ("r", RandomForestRegressor(300, random_state=42, n_jobs=-1))]).fit(X[tr], ys[tr])
        mc = Pipeline([("s", StandardScaler()),
                       ("r", RandomForestRegressor(300, random_state=42, n_jobs=-1))]).fit(X[tr], yc[tr])
        pred[te] = np.degrees(np.arctan2(ms.predict(X[te]), mc.predict(X[te])))
    err = np.abs((pred - ang + 180) % 360 - 180)
    out = pd.DataFrame(dict(subject=subj, session=sess, target=tgt,
                            drawn_ang=ang, pred_ang=pred, abs_err=err))
    out.to_csv(os.path.join(OUT, "angle_regression.csv"), index=False)
    from scipy.stats import pearsonr
    dx = np.array([k["dx"].get(g, np.nan) for g in gid])[ok]
    dy = np.array([k["dy"].get(g, np.nan) for g in gid])[ok]
    gy = fdf["gyro_y_netrot"].values[ok]
    gz = fdf["gyro_z_netrot"].values[ok]
    m = np.isfinite(dx) & np.isfinite(gy)
    rzy = pearsonr(gz[m], dy[m])
    ryx = pearsonr(gy[m], dx[m])
    pd.DataFrame([dict(pair="gyro_z_net vs dy(up)", r=rzy[0], p=rzy[1]),
                  dict(pair="gyro_y_net vs dx(right)", r=ryx[0], p=ryx[1])]
                 ).to_csv(os.path.join(OUT, "joystick_corr.csv"), index=False)
    print(f"  angle decoding: median err {np.median(err):.1f}°, "
          f"within30 {np.mean(err<=30)*100:.0f}%; joystick r(gz,dy)={rzy[0]:+.2f} "
          f"r(gy,dx)={ryx[0]:+.2f}", flush=True)


def run_streaming():
    """Two-stroke accuracy from growing prefixes of the IMU window, and each stroke's commitment point."""
    import models_rocket as mrk
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import LabelEncoder
    X10, fdf, meta, fp = ca.load_or_build_cache()
    two = ~fdf["onestroke"].values
    le = LabelEncoder().fit(fdf["target"])
    y = le.transform(fdf["target"])[two]
    groups = fdf["session"].values[two]
    subj = fdf["subject"].values[two]
    X = X10[two]
    fracs = np.round(np.arange(0.2, 1.001, 0.1), 2)
    preds = np.zeros((len(y), len(fracs)), int)
    for fi, f in enumerate(fracs):
        # keep the first fraction f of each channel and stretch it back to N_T samples;
        # the log-duration channel is scaled to the shorter window
        k = max(9, int(round(ca.N_T * f)))
        Xf = X.copy()
        trunc = X[:, :, :k]
        src = np.linspace(0, 1, k); dst = np.linspace(0, 1, ca.N_T)
        for c in range(9):
            Xf[:, c] = np.apply_along_axis(lambda v: np.interp(dst, src, v), 1, trunc[:, c])
        Xf[:, 9] = np.log1p(np.expm1(X[:, 9, 0]) * f)[:, None]
        yp = np.zeros_like(y)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(Xf, y, groups):
            p = mrk.fit_predict_rocket(Xf[tr], y[tr], Xf[te], 8, num_kernels=4000)
            yp[te] = p.argmax(1)
        preds[:, fi] = yp
        print(f"  streaming f={f:.1f} acc {(yp==y).mean()*100:.1f}%", flush=True)
    # commitment point: the earliest fraction from which every later prediction is correct
    # (NaN when the full-window prediction is wrong)
    commit = np.full(len(y), np.nan)
    for i in range(len(y)):
        for fi in range(len(fracs)):
            if np.all(preds[i, fi:] == y[i]):
                commit[i] = fracs[fi]; break
    acc_by_frac = (preds == y[:, None]).mean(0) * 100
    pd.DataFrame(dict(frac=fracs, accuracy=acc_by_frac)).to_csv(
        os.path.join(OUT, "streaming_accuracy.csv"), index=False)
    pd.DataFrame(dict(subject=subj, commit_frac=commit)).to_csv(
        os.path.join(OUT, "streaming_commit.csv"), index=False)
    med = np.nanmedian(commit)
    print(f"  median commitment fraction {med:.2f}", flush=True)


def run_biometric():
    """Identify the participant from one stroke's IMU tensor, folds grouped by session."""
    import models_rocket as mrk
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import accuracy_score
    X10, fdf, meta, fp = ca.load_or_build_cache()
    le = LabelEncoder().fit(fdf["subject"])
    y = le.transform(fdf["subject"])
    groups = fdf["session"].values
    yp = np.zeros_like(y)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X10, y, groups):
        p = mrk.fit_predict_rocket(X10[tr], y[tr], X10[te], len(le.classes_),
                                   num_kernels=8000)
        yp[te] = p.argmax(1)
    acc = accuracy_score(y, yp) * 100
    cm = pd.crosstab(le.inverse_transform(y), le.inverse_transform(yp))
    cm.to_csv(os.path.join(OUT, "biometric_confusion.csv"))
    pd.DataFrame([dict(accuracy=acc, chance=100 / len(le.classes_),
                       n_classes=len(le.classes_))]).to_csv(
        os.path.join(OUT, "biometric_acc.csv"), index=False)
    print(f"  participant ID from one stroke: {acc:.1f}% "
          f"(chance {100/len(le.classes_):.1f}%)", flush=True)


CMDS = dict(regress=run_regress, streaming=run_streaming, biometric=run_biometric)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    order = ["regress", "streaming", "biometric"]
    for c in (order if which == "all" else [which]):
        print(f"[{c}]", flush=True)
        CMDS[c]()


if __name__ == "__main__":
    main()
