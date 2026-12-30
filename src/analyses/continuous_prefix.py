#!/usr/bin/env python3
"""Bearing and endpoint error from a prefix of each stroke (Section 5.6, para 1; Section 6.2; Table 3, row 5).

Features are recomputed on the truncated inertial segment and the session-grouped forests refitted to the whole
stroke's targets. Window prefixes keep 25 to 100% of the segment's samples; touch prefixes end 50 ms plus 25
to 100% of the finger's down-to-lift time into the segment. Reads the cache, raw sessions and the output of
continuous_decoders.py; writes a5_prefix_*.csv to outputs/results/continuous_prefix (python3 continuous_prefix.py).
"""
import _setup  # noqa: F401
import os
import time

import numpy as np
import pandas as pd

import helpers as rc
import paths

OUT = paths.out_dir("results", "continuous_prefix")
T0 = time.time()


def log(m):
    print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)


X10, fdf, meta, fp = rc.load_cache()
k = rc.kinematics()
assert (k["gesture_id"].values == fdf["gesture_id"].values).all()
kg = k.set_index("gesture_id")
gid = fdf["gesture_id"].values
subj = fdf["subject"].values
sess = fdf["session"].values
X_full, cols = rc.igp.xy(fdf)
CW = rc.crosswalk()
ang = rc.drawn_angle_runregress(kg, gid)
dx, dy = rc.endpoint_mm(kg, gid)
splits = rc.session_splits(X_full, sess)

segments, meta2 = rc.igp.load_validated_segments(rc.igp.DATA_DIR)
pos = {g: i for i, g in enumerate(gid)}
order = np.argsort([pos[g] for g in meta2["gesture_id"]])
segments = [segments[i] for i in order]
meta2 = meta2.iloc[order].reset_index(drop=True)
assert (meta2["gesture_id"].values == gid).all(), "segment order differs from cache"
for c in ("subject", "session", "hand", "onestroke", "target"):
    assert (meta2[c].values == meta[c].values).all(), c
log(f"loaded {len(segments)} raw segments")


def truncate(kind, f):
    """Window: first round(f x length) samples. Touch: samples up to 50 ms + f x touch duration."""
    out, nsamp, dur = [], [], []
    for seg, dtouch in zip(segments, k["dur_touch_ms"].values):
        if kind == "window":
            n = max(3, int(round(len(seg) * f)))
            s = seg.iloc[:n]
        else:
            t = seg["timestamp_ms"].values.astype(float)
            keep = (t - t[0]) <= 50.0 + f * dtouch
            n = max(3, int(keep.sum()))
            s = seg.iloc[:n]
        s = s.reset_index(drop=True)
        out.append(s)
        nsamp.append(len(s))
        tt = s["timestamp_ms"].values.astype(float)
        dur.append(tt[-1] - tt[0])
    return out, np.array(nsamp), np.array(dur)


A1PATH = os.path.join(paths.out_dir("results", "continuous_decoders"), "a1_continuous_predictions.csv")
# Prefix features and fitted predictions are stored here so a rerun skips finished items.
STAGE = paths.out_dir("cache", "continuous_prefix")
FEAT = {}


def features(kind, f):
    tag = f"{kind}_{int(f*100)}"
    p = os.path.join(STAGE, f"X_{tag}.npz")
    if tag not in FEAT:
        if os.path.exists(p):
            z = np.load(p)
            FEAT[tag] = (z["X"], z["nsamp"], z["dur"])
        else:
            segs_f, nsamp, dur = truncate(kind, f)
            fdf_f = rc.igp.build_features(segs_f, meta2, mirror=True, shape=True, physics=True)
            Xf, cf = rc.igp.xy(fdf_f)
            assert cf == cols
            np.savez_compressed(p, X=Xf, nsamp=nsamp, dur=dur)
            FEAT[tag] = (Xf, nsamp, dur)
            log(f"{tag}: features built (median prefix {np.median(dur):.0f} ms)")
    return FEAT[tag]


def staged_fit(name, fn):
    p = os.path.join(STAGE, f"pred_{name}.npz")
    if os.path.exists(p):
        z = np.load(p)
        return tuple(z[k] for k in sorted(z.files))
    out = fn()
    np.savez_compressed(p, **{f"a{i}": v for i, v in enumerate(out)})
    return out


plan = [("window", 0.25, "bearing"), ("window", 0.50, "bearing"), ("window", 0.75, "bearing"),
        ("touch", 1.00, "bearing"), ("touch", 0.50, "bearing"),
        ("window", 0.25, "endpoint"), ("window", 0.50, "endpoint"),
        ("window", 0.75, "endpoint"),
        ("touch", 0.25, "bearing"), ("touch", 0.75, "bearing"),
        ("window", 1.00, "bearing"), ("window", 1.00, "endpoint"),
        ("touch", 1.00, "endpoint"), ("touch", 0.50, "endpoint"),
        ("touch", 0.25, "endpoint"), ("touch", 0.75, "endpoint")]
rows, perrows = [], []
PRED = pd.DataFrame(dict(gesture_id=gid, subject=subj, session=sess))
for kind, f, what in plan:
    tag = f"{kind}_{int(f*100)}"
    if kind == "window" and f == 1.0:
        # the full window is the session-grouped decoder itself
        A1 = pd.read_csv(A1PATH)
        assert (A1["gesture_id"].values == gid).all()
        err = A1["err_ang_rf"].values if what == "bearing" else A1["err_end_rf"].values
        nsamp = np.array([len(s) for s in segments])
        dur = np.array([s["timestamp_ms"].values[-1] - s["timestamp_ms"].values[0]
                        for s in segments], float)
        src = "continuous_decoders"
    else:
        Xf, nsamp, dur = features(kind, f)
        if what == "bearing":
            (pb,) = staged_fit(f"bearing_{tag}", lambda: (rc.fit_bearing(Xf, ang, splits),))
            err = rc.wrap_err(pb, ang)
        else:
            px, py = staged_fit(f"endpoint_{tag}", lambda: rc.fit_xy(Xf, dx, dy, splits))
            err = np.hypot(px - dx, py - dy)
        src = "fitted here"
    log(f"{tag} {what}: median {np.median(err):.2f}")
    PRED[f"err_{what}_{tag}"] = err
    extra = dict(prefix_kind=kind, fraction=f, source=src,
                 median_prefix_samples=float(np.median(nsamp)),
                 median_prefix_duration_ms=float(np.median(dur)))
    q = "bearing error (deg)" if what == "bearing" else "endpoint error (mm)"
    r, per = rc.summarize(err, subj, q, extra)
    if what == "bearing":
        r["within_22_5_pct"] = float((err <= 22.5).mean() * 100)
    rows.append(r)
    for s_ in per:
        perrows.append(dict(subject=s_, paper_id=CW[s_], prefix_kind=kind, fraction=f,
                            quantity=q, median=per[s_]))
    pd.DataFrame(rows).sort_values(["quantity", "prefix_kind", "fraction"]).to_csv(
        os.path.join(OUT, "a5_prefix_summary.csv"), index=False)
    pd.DataFrame(perrows).to_csv(os.path.join(OUT, "a5_prefix_per_participant.csv"),
                                 index=False)
    PRED.to_csv(os.path.join(OUT, "a5_prefix_predictions.csv"), index=False)

S = pd.DataFrame(rows).sort_values(["quantity", "prefix_kind", "fraction"])
pd.set_option("display.width", 250)
print(S[["prefix_kind", "fraction", "quantity", "median_prefix_duration_ms", "pooled_median",
         "pooled_ci_lo", "pooled_ci_hi", "participant_median", "participant_median_ci_lo",
         "participant_median_ci_hi", "pooled_mean"]].round(2).to_string(index=False))
log("done")
