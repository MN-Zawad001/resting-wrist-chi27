#!/usr/bin/env python3
"""Calibration-grid geometry and the two labeling frames (tablet frame vs each participant's grid frame).

Section 5.1 paras 1, 2 and 4; Table 3 row 9b: class-distribution homogeneity in both frames
(chi2 = 251 and 99), label agreement (62%) and the change in leave-one-participant-out accuracy
after re-labeling (7.8 points, Wilcoxon p = .005). Reads the raw data folder (calibration and
strokes); writes calibration_summary.json, calibration_geometry.csv and the class-count tables to
results/calibration_frames/. Run: python3 calibration_frames.py
"""
import _setup  # noqa: F401
import contextlib
import io
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, wilcoxon
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

import paths
import engine as gaf
import pipeline as igp

OUT = paths.out_dir("results", "calibration_frames")
ROT_SPLIT = 25.0


def grid_metrics(cal):
    """Rotation, aspect, skew and axis lengths of one participant's 3 x 3 calibration grid."""
    hx = cal["Middle Right"][0] - cal["Middle Left"][0]
    hy = cal["Middle Right"][1] - cal["Middle Left"][1]
    vx = cal["Bottom Center"][0] - cal["Top Center"][0]
    vy = cal["Bottom Center"][1] - cal["Top Center"][1]
    rot = np.degrees(np.arctan2(-hy, hx))
    w, h = np.hypot(hx, hy), np.hypot(vx, vy)
    skew = np.degrees(np.arccos(np.clip((hx * vx + hy * vy) / (w * h), -1, 1)))
    return dict(rot_deg=rot, h_axis=w, v_axis=h, aspect=w / h, skew_deg=skew)


def load_all():
    with contextlib.redirect_stdout(io.StringIO()):
        pairs, cal_by_subject, _ = gaf.load_multi(paths.DATA_DIR, None)
        segments, meta = igp.load_validated_segments(paths.DATA_DIR)
    return pairs, cal_by_subject, segments, meta


def relabel_grid_frame(pairs, cal_by_subject, meta):
    """Grid-frame label of every stroke: direction8 of the expected bearing minus the grid rotation."""
    rot = {s: grid_metrics(c)["rot_deg"] for s, c in cal_by_subject.items()}
    lut = {}
    for m in pairs:
        cal, subj = m["cal"], m["subject"]
        sdf = m["sensor"]; sess = str(sdf["session_id"].iloc[0])[:8]
        for tid in sdf["trial_index"].unique():
            st = sdf[sdf["trial_index"] == tid]
            fl, tl = st["from_dot_label"].iloc[0], st["to_dot_label"].iloc[0]
            ang = gaf.expected_angle(cal, fl, tl)
            lut[f"{subj}|{sess}|{int(tid)}"] = gaf.direction8(ang - rot[subj])
    grid_lab = [lut.get(g) for g in meta["gesture_id"]]
    return grid_lab, rot


def homogeneity(meta, col):
    """Chi-square test of participant x class counts for one labeling."""
    ct = pd.crosstab(meta["subject"], meta[col])
    chi2, p, dof, _ = chi2_contingency(ct.values)
    return chi2, dof, p, ct


def loso_acc(fdf, subjects=None, label_col="target"):
    """Leave-one-participant-out Extra Trees accuracy for each held-out participant."""
    d = fdf if subjects is None else fdf[fdf["subject"].isin(subjects)].reset_index(drop=True)
    feat = [c for c in d.columns if c not in igp.META_COLS and c != "grid_target"]
    X = d[feat].values
    y = LabelEncoder().fit_transform(d[label_col].values)
    out = {}
    for s in sorted(d["subject"].unique()):
        te = (d["subject"] == s).values
        if te.sum() == 0 or len(np.unique(y[~te])) < 2:
            continue
        clf = ExtraTreesClassifier(n_estimators=400, random_state=igp.RANDOM_STATE, n_jobs=-1)
        clf.fit(X[~te], y[~te])
        out[s] = accuracy_score(y[te], clf.predict(X[te]))
    return out


def main():
    print("loading...", flush=True)
    pairs, cal_by_subject, segments, meta = load_all()
    grid_lab, rot = relabel_grid_frame(pairs, cal_by_subject, meta)
    meta = meta.copy(); meta["grid_target"] = grid_lab
    n_missing = meta["grid_target"].isna().sum()
    if n_missing:
        print(f"  WARNING: {n_missing} gestures had no grid-frame label; dropping them")
        keep = meta["grid_target"].notna().values
        meta = meta[keep].reset_index(drop=True)
        segments = [s for s, k in zip(segments, keep) if k]

    rows = []
    for s in sorted(cal_by_subject):
        g = grid_metrics(cal_by_subject[s])
        g["subject"] = s
        g["cohort"] = "rotated" if abs(g["rot_deg"]) >= ROT_SPLIT else "aligned"
        rows.append(g)
    geo = pd.DataFrame(rows)[["subject", "cohort", "rot_deg", "aspect", "skew_deg", "h_axis", "v_axis"]]
    geo = geo.sort_values("rot_deg").reset_index(drop=True)
    geo.to_csv(os.path.join(OUT, "calibration_geometry.csv"), index=False)
    print("\n=== 1. GRID GEOMETRY ===")
    print(geo.round(2).to_string(index=False))
    aligned = geo[geo.cohort == "aligned"].subject.tolist()
    rotated = geo[geo.cohort == "rotated"].subject.tolist()
    print(f"\n  axis-aligned (|rot| < {ROT_SPLIT:.0f} deg), n={len(aligned)}")
    print(f"  rotated      (|rot| >= {ROT_SPLIT:.0f} deg), n={len(rotated)}: {rotated}")

    print("\n=== 2. LABEL FRAME: screen (frozen) vs grid-aligned ===")
    c1, d1, p1, ct_s = homogeneity(meta, "target")
    c2, d2, p2, ct_g = homogeneity(meta, "grid_target")
    print(f"  class distribution x participant, SCREEN frame: chi2={c1:.1f} dof={d1} p={p1:.3g}")
    print(f"  class distribution x participant, GRID   frame: chi2={c2:.1f} dof={d2} p={p2:.3g}")
    agree = (meta["target"] == meta["grid_target"]).mean() * 100
    print(f"  labels agree on {agree:.1f}% of gestures overall")
    per = (meta["target"] == meta["grid_target"]).groupby(meta["subject"]).mean() * 100
    print("\n  per-wearer label agreement (screen vs grid frame):")
    for s in geo.subject:
        print(f"    {s:14s} rot={rot[s]:+6.1f} deg   agreement {per[s]:5.1f}%")
    ct_s.to_csv(os.path.join(OUT, "class_counts_screen_frame.csv"))
    ct_g.to_csv(os.path.join(OUT, "class_counts_grid_frame.csv"))

    summary = dict(n_subjects=int(meta.subject.nunique()), n_gestures=int(len(meta)),
                   rot_split_deg=ROT_SPLIT, aligned=aligned, rotated=rotated,
                   chi2_screen=float(c1), p_screen=float(p1),
                   chi2_grid=float(c2), p_grid=float(p2),
                   label_agreement_pct=float(agree))

    print("\n=== 3. LOSO under both labelling frames (Extra Trees, mirrored features) ===")
    fdf = igp.build_features(segments, meta, mirror=True, shape=True, physics=True)
    fdf["grid_target"] = meta["grid_target"].values

    res = {}
    for frame, col in [("screen", "target"), ("grid", "grid_target")]:
        f2 = fdf.copy()
        if col == "grid_target":
            f2["target"] = f2["grid_target"]
        acc = loso_acc(f2, None, "target")
        res[frame] = acc
        m, lo, hi = igp.mean_ci(list(acc.values()))
        print(f"  {frame:6s} frame LOSO: mean {m*100:5.1f}% [{lo*100:.1f}-{hi*100:.1f}]")
    common = sorted(set(res["screen"]) & set(res["grid"]))
    a = np.array([res["screen"][s] for s in common])
    b = np.array([res["grid"][s] for s in common])
    try:
        st, pw = wilcoxon(a, b)
    except ValueError:
        st, pw = np.nan, np.nan
    print(f"  paired Wilcoxon across {len(common)} wearers: p={pw:.4g}  "
          f"(grid - screen = {(b-a).mean()*100:+.1f} pts)")
    print("\n  per-wearer:")
    for s in geo.subject:
        if s in res["screen"]:
            print(f"    {s:14s} {geo.set_index('subject').loc[s,'cohort']:8s} "
                  f"rot={rot[s]:+6.1f}   screen {res['screen'][s]*100:5.1f}%   "
                  f"grid {res['grid'][s]*100:5.1f}%   delta {(res['grid'][s]-res['screen'][s])*100:+5.1f}")
    summary["loso_screen_mean"] = float(np.mean(list(res["screen"].values())) * 100)
    summary["loso_grid_mean"] = float(np.mean(list(res["grid"].values())) * 100)
    summary["loso_wilcoxon_p"] = float(pw) if pw == pw else None

    json.dump(summary, open(os.path.join(OUT, "calibration_summary.json"), "w"), indent=1)
    print(f"\nwrote {OUT}/calibration_summary.json")


if __name__ == "__main__":
    main()
