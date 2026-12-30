#!/usr/bin/env python3
"""Per-stroke kinematics table for the validated strokes (touch path and IMU segment).

Supports the dataset counts in Sections 4.3 and 4.4 (16 participants, 67 sessions,
4,130 strokes, 3,626 two-stroke and 504 one-stroke trials, 239 to 304 per participant)
and is the input of several later scripts. Reads the raw data folder and the
validation-weighted blend predictions; writes results/stroke_kinematics/gesture_kinematics.csv.
Run: python3 stroke_kinematics.py
"""

import _setup  # noqa: F401
import os

import numpy as np
import pandas as pd

import paths
import harness as ca

gaf = ca.gaf
igp = ca.igp
OUT = paths.out_dir("results", "stroke_kinematics")
SCREEN_MM_X, SCREEN_MM_Y = 285.0, 213.6
CARDINALS = {"N", "E", "S", "W"}


def _perp_bulge(x, y):
    """Largest perpendicular deviation from the chord, as a fraction of chord length."""
    if len(x) < 3:
        return 0.0
    d0 = np.array([x[-1] - x[0], y[-1] - y[0]])
    L = np.hypot(*d0)
    if L < 1e-6:
        return 0.0
    n = np.array([-d0[1], d0[0]]) / L
    dev = np.abs((np.stack([x - x[0], y - y[0]], 1) @ n))
    return float(dev.max() / L)


def winner_correct():
    """Map gesture_id to (correct, confidence) for the validation-weighted blend."""
    X10, fdf, meta, fp = ca.load_or_build_cache()
    slug = "a3-incept+valblend__InceptionTime_(val-weighted)__within_vblend"
    if not os.path.exists(os.path.join(ca.dirs()["pred"], slug + ".npz")):
        slug = "a3-incept+ft__InceptionTime_FT__within_ft"
    p = os.path.join(ca.dirs()["pred"], f"{slug}.npz")
    if not os.path.exists(p):
        return {}
    d = np.load(p, allow_pickle=False)
    gid = meta["gesture_id"].values
    out = {}
    for ri, yt, yp, cf in zip(d["row_idx"], d["y_true"], d["y_pred"], d["conf"]):
        out[gid[int(ri)]] = (int(yt == yp), float(cf))
    return out


def main():
    corr = winner_correct()
    pairs, _cal, _methods = gaf.load_multi(igp.DATA_DIR)
    rows = []
    for m in pairs:
        subj = m["subject"]
        cal = m["cal"]
        sdf = m["sensor"]
        tdf = m["touch"]
        val = gaf.validate_session(cal, sdf, tdf, m, subj)
        sess = str(sdf["session_id"].iloc[0])[:8]
        for r in val[val["keep"]].itertuples():
            # IMU window starts 50 ms before the touch leg of interest, as in the engine
            st = sdf[sdf["trial_index"] == r.trial]
            st = st[st["timestamp_ms"] >= r.split_ts - 50].reset_index(drop=True)
            tt = tdf[tdf["trial_index"] == r.trial].sort_values(
                "timestamp_ms").reset_index(drop=True)
            si = gaf.leg_split_index(cal, tt, r.from_lbl)
            leg = tt.iloc[si:].reset_index(drop=True)
            if len(st) < 3 or len(leg) < 3:
                continue
            x = leg["normalized_x"].values * SCREEN_MM_X
            y = leg["normalized_y"].values * SCREEN_MM_Y
            dl = np.hypot(np.diff(x), np.diff(y))
            path_len = float(dl.sum())
            disp = float(np.hypot(x[-1] - x[0], y[-1] - y[0]))
            tt_ms = leg["timestamp_ms"].values.astype(float)
            dur_touch_s = max(1e-3, (tt_ms[-1] - tt_ms[0]) / 1000.0)
            seg_dt = np.diff(tt_ms) / 1000.0
            inst = dl / np.clip(seg_dt, 1e-3, None)
            rot = st["rotation_magnitude"].values.astype(float)
            acc = st["accel_magnitude"].values.astype(float)
            it = st["timestamp_ms"].values.astype(float)
            dur_imu = max(1e-3, (it[-1] - it[0]))
            gy = st[["gyro_x", "gyro_y", "gyro_z"]].values.astype(float)
            idt = np.clip(np.diff(it) / 1000.0, 0, 0.1)
            netrot = np.sum(0.5 * (gy[:-1] + gy[1:]) * idt[:, None], axis=0) \
                if len(gy) > 1 else np.zeros(3)
            c, cf = corr.get(f"{subj}|{sess}|{int(r.trial)}", (np.nan, np.nan))
            rows.append(dict(
                subject=subj, session=sess, trial=int(r.trial),
                guided=bool(m["guided"]), condition=str(r.condition),
                onestroke=(r.from_lbl == "Center"),
                direction8=r.direction8,
                cardinal=(r.direction8 in CARDINALS),
                from_dot=str(r.from_lbl), to_dot=str(r.to_lbl),
                start_x=float(leg["normalized_x"].iloc[0]),
                start_y=float(leg["normalized_y"].iloc[0]),
                end_x=float(leg["normalized_x"].iloc[-1]),
                end_y=float(leg["normalized_y"].iloc[-1]),
                gesture_id=f"{subj}|{sess}|{int(r.trial)}",
                path_len_mm=path_len, disp_mm=disp,
                straightness=(disp / path_len if path_len > 1e-6 else 0.0),
                bulge=_perp_bulge(x, y),
                finger_speed_mm_s=path_len / dur_touch_s,
                finger_peak_speed_mm_s=float(np.percentile(inst, 95)) if len(inst) else 0.0,
                dur_touch_ms=dur_touch_s * 1000.0,
                dur_ms=dur_imu, n_samples=len(st),
                gyro_speed_mean=float(rot.mean()), gyro_speed_peak=float(rot.max()),
                gyro_energy=float(np.mean(rot ** 2)),
                accel_mean=float(acc.mean()), accel_peak=float(acc.max()),
                accel_energy=float(np.mean(acc ** 2)),
                net_rotation_mag=float(np.hypot(netrot[1], netrot[2])),
                peak_gyro_frac=float(np.argmax(rot) / max(1, len(rot) - 1)),
                correct=c, conf=cf))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "gesture_kinematics.csv"), index=False)
    print(f"kinematics: {len(df)} gestures, {df['subject'].nunique()} subjects "
          f"-> {OUT}/gesture_kinematics.csv")
    print(df.groupby("subject").size().to_dict())


if __name__ == "__main__":
    main()
