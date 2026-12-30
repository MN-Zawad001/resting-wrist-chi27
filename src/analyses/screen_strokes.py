#!/usr/bin/env python3
"""Second-stage screening of validated strokes (Section 4.4; Appendix A, Screening).

Reads the raw sessions in paths.DATA_DIR and writes excluded_trials.csv,
outlier_summary.txt and outlier_report.png to outputs/screening; every later
load applies excluded_trials.csv. Run once, before any other script and with no
earlier excluded_trials.csv present: python3 screen_strokes.py
"""
import _setup  # noqa: F401
import argparse, os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

import engine as gaf
import paths

Z_THRESH = 3.5
Z_SUPPORT = 2.5
IF_CONTAM = 0.03
PARTICIPANT_WARN = 20.0
CORE_METRICS = ["dur", "amp", "mean_spd", "gyro_energy", "accel_energy"]


def robust_z(x):
    """Absolute distance from the median in units of the scaled MAD."""
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    if mad < 1e-12:
        return np.zeros_like(x)
    return np.abs(x - med) / mad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    dd = paths.out_dir("screening")
    pairs, _cal_by_subject, _subj_methods = gaf.load_multi(args.data, None)
    val = pd.concat([gaf.validate_session(m["cal"], m["sensor"], m["touch"], m, m["subject"]) for m in pairs],
                    ignore_index=True)

    rows = []
    for m in pairs:
        sdf, tdf, m_cal = m["sensor"], m["touch"], m["cal"]
        short = str(sdf["session_id"].iloc[0])[:8]
        for r in val[(val["session"] == short) & val["keep"]].itertuples():
            st = sdf[(sdf["trial_index"] == r.trial) & (sdf["timestamp_ms"] >= r.split_ts - 50)].reset_index(drop=True)
            tt = tdf[tdf["trial_index"] == r.trial].sort_values("timestamp_ms").reset_index(drop=True)
            si = gaf.leg_split_index(m_cal, tt, r.from_lbl)
            leg = tt.iloc[si:].reset_index(drop=True)
            if len(st) < 5 or len(leg) < 4:
                continue
            x, y, tl = leg["normalized_x"].values, leg["normalized_y"].values, leg["timestamp_ms"].values
            d = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2)
            spd = d / np.maximum(np.diff(tl) / 1000.0, 1e-3)
            feat = gaf.extract_gesture_features(st)
            rows.append(dict(subject=m["subject"], session=short, trial=int(r.trial),
                             dur=tl[-1] - tl[0], amp=float(np.hypot(x[-1] - x[0], y[-1] - y[0])),
                             mean_spd=float(np.mean(spd)),
                             gyro_energy=feat["rotation_magnitude_freq_energy"],
                             accel_energy=feat["accel_magnitude_freq_energy"],
                             **{f"f_{k}": v for k, v in feat.items()}))
    df = pd.DataFrame(rows)
    print(f"validated gestures entering outlier screen: {len(df)}  |  participants: {df['subject'].nunique()}")

    # z-scores are computed within each participant, so a participant who is
    # slower or faster than the others overall is not removed as a whole.
    for c in CORE_METRICS:
        df[f"z_{c}"] = df.groupby("subject")[c].transform(lambda s: robust_z(s.values))
    zmax = df[[f"z_{c}" for c in CORE_METRICS]].max(axis=1)
    which = df[[f"z_{c}" for c in CORE_METRICS]].idxmax(axis=1).str.replace("z_", "")
    mad_flag = zmax > Z_THRESH

    fcols = [c for c in df.columns if c.startswith("f_")]
    Xs = df.groupby("subject")[fcols].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9)).fillna(0).values
    iso = IsolationForest(contamination=IF_CONTAM, random_state=42).fit(Xs)
    if_flag = iso.predict(Xs) == -1

    # A forest flag alone does not remove a stroke; it needs a supporting
    # robust z on one of the core metrics.
    excluded = mad_flag | (if_flag & (zmax > Z_SUPPORT))
    df["excluded"] = excluded
    df["reason"] = np.where(mad_flag, "robust-z>" + str(Z_THRESH) + " on " + which,
                            np.where(if_flag & (zmax > Z_SUPPORT), "isolation-forest + z>" + str(Z_SUPPORT), ""))

    print(f"\nEXCLUDED: {excluded.sum()} / {len(df)} gestures ({excluded.mean()*100:.1f}%)")
    lines = [f"Outlier screen: {excluded.sum()}/{len(df)} gestures excluded ({excluded.mean()*100:.1f}%)",
             f"thresholds: robust-z>{Z_THRESH} (per participant), IsolationForest contam={IF_CONTAM} with z>{Z_SUPPORT}", ""]
    for subj, sub in df.groupby("subject"):
        pct = sub["excluded"].mean() * 100
        warn = "  << check this participant" if pct > PARTICIPANT_WARN else ""
        line = f"  {subj}: {sub['excluded'].sum()}/{len(sub)} excluded ({pct:.1f}%){warn}"
        print(line); lines.append(line)

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ok, bad = df[~df.excluded], df[df.excluded]
    ax[0].scatter(ok["dur"], ok["amp"] * 285, s=16, color="#185FA5", alpha=0.5, label="kept")
    ax[0].scatter(bad["dur"], bad["amp"] * 285, s=45, color="#C0392B", marker="x", label="excluded")
    ax[0].set_xlabel("duration (ms)"); ax[0].set_ylabel("amplitude (mm)")
    ax[0].set_title("Excluded gestures in duration × amplitude", fontweight="bold", fontsize=11)
    ax[0].legend(fontsize=9); ax[0].spines[["top", "right"]].set_visible(False)
    counts = df.groupby("subject")["excluded"].agg(["sum", "count"])
    ax[1].bar(range(len(counts)), counts["sum"] / counts["count"] * 100, color="#E08A2B")
    ax[1].axhline(PARTICIPANT_WARN, color="#C0392B", ls="--", lw=1.2, label=f"review threshold ({PARTICIPANT_WARN:.0f}%)")
    ax[1].set_xticks(range(len(counts))); ax[1].set_xticklabels(counts.index, rotation=30, ha="right", fontsize=8)
    ax[1].set_ylabel("% of gestures excluded"); ax[1].set_title("Exclusion rate per participant", fontweight="bold", fontsize=11)
    ax[1].legend(fontsize=9); ax[1].spines[["top", "right"]].set_visible(False)
    fig.suptitle("Outlier screening report", fontsize=13, fontweight="bold")
    fig.tight_layout()

    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return
    out_csv = os.path.join(dd, "excluded_trials.csv")
    df[df.excluded][["subject", "session", "trial", "reason"] + CORE_METRICS].to_csv(out_csv, index=False)
    fig.savefig(os.path.join(dd, "outlier_report.png"), dpi=150, bbox_inches="tight")
    with open(os.path.join(dd, "outlier_summary.txt"), "w") as f:
        f.write("\n".join(lines))
    print(f"\nWrote {out_csv}\n      {os.path.join(dd,'outlier_report.png')}\n      {os.path.join(dd,'outlier_summary.txt')}")
    print("Later scripts apply these exclusions when they load the data.")


if __name__ == "__main__":
    main()
