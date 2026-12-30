#!/usr/bin/env python3
"""Touch-path shape: circle-fit arc radius and participant identification from the touch path alone.

fig_ps01: Section 3.1 para 3 (median arc radius 78 mm). fig_ps04: Section 5.5 para 1;
Table 3 row 18 (15.6% from the touch trajectory alone). Reads the raw data folder; writes two
figures and PATHSHAPE_README.md (captions with the values) to results/path_shape/.
Run: python3 path_shape.py [--data DATA_DIR]
"""
import _setup  # noqa: F401
import argparse
import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import stats as scipy_stats
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

import paths
import engine as gaf

OUTDIR = paths.out_dir("results", "path_shape")

# normalized_x is relative to the canvas width (285 mm) and normalized_y to the canvas height,
# so y is scaled by 285 * 1024 / 1366 = 213.6 mm to keep distances isotropic
MM = 285.0
MMY = MM * 1024.0 / 1366.0
# participant drawn as left-wrist (L) in the plots and used in the bulge sign-flip test
LEFTY = "P15"
N_RESAMPLE = 32
BLUE, GREEN, ORANGE, RED, GREY = "#185FA5", "#1D9E75", "#E08A2B", "#C0392B", "#888888"
DIRS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
CAPS = {}
SUMMARY = []


def plab(p):
    return f"{p} (L)" if p == LEFTY else p


def note(label, text):
    SUMMARY.append((label, text))


def save(fig, name, cap, bottom=0.22):
    """Save a figure with its caption under it and keep the caption for the README."""
    os.makedirs(OUTDIR, exist_ok=True)
    fig.subplots_adjust(bottom=bottom)
    fig.text(0.5, 0.02, cap, ha="center", va="bottom", fontsize=8.5,
             style="italic", wrap=True, color="#333")
    fig.savefig(os.path.join(OUTDIR, name), dpi=150, bbox_inches="tight")
    plt.close(fig)
    CAPS[name] = cap
    print(f"  saved {name}")


def sig_star(p):
    """Significance stars for a p-value."""
    if p is None or np.isnan(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def stats_box(ax, text, loc="auto", vals=None):
    """Write a statistics box inside the axes, placed away from the data."""
    if loc == "auto":
        lo, hi = ax.get_ylim()
        top_heavy = (np.median(vals) > (lo + hi) / 2) if vals is not None and len(vals) else False
        loc = "lower" if top_heavy else "upper"
    y, va = (0.03, "bottom") if loc == "lower" else (0.97, "top")
    ax.text(0.03, y, text, transform=ax.transAxes, va=va, ha="left", fontsize=8.5,
            bbox=dict(facecolor="white", edgecolor="#ccc", alpha=0.88, pad=3))


def resample_arclen(x, y, n=N_RESAMPLE):
    """Resample a path to n points equally spaced along its arc length."""
    d = np.hypot(np.diff(x), np.diff(y))
    s = np.concatenate([[0.0], np.cumsum(d)])
    if s[-1] <= 1e-9:
        return None
    si = np.linspace(0.0, s[-1], n)
    return np.interp(si, s, x), np.interp(si, s, y)


def chord_frame(x, y):
    """Coordinates along the chord and signed perpendicular deviation (+ = left of travel, y up)."""
    X, Y = np.asarray(x, float), -np.asarray(y, float)
    dx, dy = X[-1] - X[0], Y[-1] - Y[0]
    L = np.hypot(dx, dy)
    if L < 1e-9:
        return None
    ux, uy = dx / L, dy / L
    rx, ry = X - X[0], Y - Y[0]
    return rx * ux + ry * uy, -rx * uy + ry * ux


def kasa_circle(x, y):
    """Algebraic (Kasa) least-squares circle fit; returns center x, center y and radius."""
    A = np.column_stack([x, y, np.ones(len(x))])
    b = x ** 2 + y ** 2
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return np.nan, np.nan, np.nan
    cx, cy = sol[0] / 2.0, sol[1] / 2.0
    r2 = sol[2] + cx ** 2 + cy ** 2
    return (cx, cy, np.sqrt(r2)) if r2 > 0 else (np.nan, np.nan, np.nan)


def sparc(t_s, v, fs=60.0, pad_factor=4, fc=10.0, amp_th=0.05):
    """Spectral arc length of a speed profile (Balasubramanian et al. 2015); more negative is less smooth."""
    if len(v) < 4 or (t_s[-1] - t_s[0]) < 0.03:
        return np.nan
    n = int(round((t_s[-1] - t_s[0]) * fs)) + 1
    if n < 4:
        return np.nan
    tg = np.linspace(t_s[0], t_s[-1], n)
    vg = np.interp(tg, t_s, v)
    nfft = max(pad_factor * n, 64)
    M = np.abs(np.fft.rfft(vg, nfft))
    if M[0] <= 1e-12:
        return np.nan
    M = M / M[0]
    f = np.fft.rfftfreq(nfft, d=1.0 / fs)
    sel = f <= fc
    fsel, Msel = f[sel], M[sel]
    above = np.where(Msel >= amp_th)[0]
    if len(above) < 2:
        return np.nan
    wc = fsel[above[-1]]
    if wc <= 0:
        return np.nan
    cut = fsel <= wc
    fh = fsel[cut] / wc
    Mc = Msel[cut]
    return -float(np.sum(np.sqrt(np.diff(fh) ** 2 + np.diff(Mc) ** 2)))


def count_submovements(x, y, t_ms, skip_frac=0.2, deadband=0.10):
    """Velocity sign reversals along the chord after the first 20% of samples, with a 10% dead band."""
    cf = chord_frame(x, y)
    if cf is None:
        return np.nan
    proj = cf[0]
    dt = np.maximum(np.diff(t_ms) / 1000.0, 1e-3)
    v = np.diff(proj) / dt
    if len(v) < 3:
        return np.nan
    peak = np.max(np.abs(v))
    if peak <= 1e-9:
        return 0
    s = np.sign(v) * (np.abs(v) > deadband * peak)
    s = s[int(np.floor(skip_frac * len(s))):]
    s = s[s != 0]
    return int(np.sum(s[1:] != s[:-1])) if len(s) > 1 else 0


def load_pathshape(data_arg):
    """One row of path-shape measures per validated stroke, plus the resampled paths."""
    pairs, cal_by_subject, _sm = gaf.load_multi(data_arg, None)
    val = pd.concat([gaf.validate_session(m["cal"], m["sensor"], m["touch"], m, m["subject"])
                     for m in pairs], ignore_index=True)
    # one participant's grid, used only to draw the canvas
    ref_cal = next(iter(cal_by_subject.values()))
    recs, rows = [], []
    for m in pairs:
        tdf, m_cal = m["touch"], m["cal"]
        short = str(m["sensor"]["session_id"].iloc[0])[:8]
        for r in val[(val["session"] == short) & val["keep"]].itertuples():
            tt = tdf[tdf["trial_index"] == r.trial].sort_values("timestamp_ms").reset_index(drop=True)
            si = gaf.leg_split_index(m_cal, tt, r.from_lbl)
            leg = tt.iloc[si:].reset_index(drop=True)
            if len(leg) < 5:
                continue
            fx = tt["normalized_x"].values * MM
            fy = tt["normalized_y"].values * MMY
            x = leg["normalized_x"].values * MM
            y = leg["normalized_y"].values * MMY
            t = leg["timestamp_ms"].values
            seg = np.hypot(np.diff(x), np.diff(y))
            path_len = float(seg.sum())
            if path_len < 1e-6:
                continue
            rs = resample_arclen(x, y)
            cf = chord_frame(*rs) if rs is not None else None
            if rs is None or cf is None:
                continue
            amp = float(np.hypot(x[-1] - x[0], y[-1] - y[0]))
            dur_s = max((t[-1] - t[0]) / 1000.0, 1e-3)
            dt = np.maximum(np.diff(t) / 1000.0, 1e-3)
            spd = seg / dt
            tm = (t[1:] + t[:-1]) / 2000.0
            dev = cf[1]
            k = int(np.argmax(np.abs(dev)))
            target = np.array(m_cal[r.to_lbl]) * [MM, MMY]
            corner = (np.array(m_cal[r.from_lbl]) * [MM, MMY]
                      if r.from_lbl != "Center" else None)
            # endpoint error along and across the task axis (leg start to target); along > 0 is overshoot
            w = target - np.array([x[0], y[0]])
            wl = np.hypot(*w)
            along = perp = np.nan
            if wl > 1e-9:
                wu = w / wl
                ev = np.array([x[-1], y[-1]]) - target
                along = float(ev @ wu)
                perp = float(ev @ np.array([-wu[1], wu[0]]))
            # circle fit only for strokes bowed by more than 1 mm
            cx = cy = rad = np.nan
            if np.abs(dev[k]) > 1.0:
                cx, cy, rad = kasa_circle(x, y)
            rows.append(dict(
                subject=m["subject"], session=short, trial=int(r.trial),
                key=f"{m['subject']}|{short}|{int(r.trial)}",
                guided=m["guided"], direction8=r.direction8,
                stroke=("one" if r.from_lbl == "Center" else "two"),
                from_lbl=r.from_lbl, to_lbl=r.to_lbl,
                dur_ms=float(t[-1] - t[0]), path_len=path_len,
                straightness=min(amp / path_len, 1.0),
                mean_speed=path_len / dur_s, peak_speed=float(np.percentile(spd, 95)),
                bulge=float(dev[k]), bulge_abs=float(np.abs(dev[k])),
                cx=cx, cy=cy, radius=rad,
                sparc=sparc(tm, spd), n_sub=count_submovements(x, y, t),
                along_err=along, perp_err=perp,
                corner_cut=(float(np.min(np.hypot(fx - corner[0], fy - corner[1])))
                            if corner is not None else np.nan)))
            recs.append(dict(x=x, y=y, t=t, rs=rs, cf=cf, target=target, corner=corner))
    df = pd.DataFrame(rows)
    print(f"  path-shape table: {len(df)} gestures | {df['subject'].nunique()} participants | "
          f"one-stroke {int((df.stroke == 'one').sum())}, two-stroke {int((df.stroke == 'two').sum())} | "
          f"SPARC computable for {int(df['sparc'].notna().sum())}")
    return df, recs, val, pairs, ref_cal


def draw_canvas(ax, ref_cal, dot_kw=None):
    """Screen rectangle and 3 x 3 calibration grid in mm, y pointing down as on the screen."""
    ax.add_patch(Rectangle((0, 0), MM, MMY, fill=False, edgecolor="#555", lw=1.2))
    for lbl, (nx, ny) in ref_cal.items():
        px, py = nx * MM, ny * MMY
        ax.plot(px, py, "o", color=(dot_kw or {}).get(lbl, "#bbb"), ms=7,
                mec="#666", mew=0.6, zorder=3)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
    ax.set_aspect("equal")
    ax.spines[["top", "right"]].set_visible(False)


def fig_ps01(df, ref_cal):
    """Signed bulge, wrist pivot and circle-fit arc radius per participant (ps_01)."""
    participants = sorted(df["subject"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.8))
    fig.subplots_adjust(wspace=0.32, top=0.86)

    # (a) mean signed bulge per direction and participant
    ax = axes[0]
    Mtx = np.full((len(DIRS), len(participants)), np.nan)
    for i, d in enumerate(DIRS):
        for j, p in enumerate(participants):
            v = df[(df.direction8 == d) & (df.subject == p)]["bulge"]
            if len(v):
                Mtx[i, j] = v.mean()
    vmax = np.nanmax(np.abs(Mtx))
    im = ax.imshow(Mtx, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(participants)))
    ax.set_xticklabels([plab(p) for p in participants], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(DIRS))); ax.set_yticklabels(DIRS, fontsize=8)
    for i in range(len(DIRS)):
        for j in range(len(participants)):
            if not np.isnan(Mtx[i, j]):
                ax.text(j, i, f"{Mtx[i, j]:+.1f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(Mtx[i, j]) > 0.6 * vmax else "#222")
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("mean signed bulge (mm, + = left of travel)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    jw = participants.index(LEFTY)
    others = [j for j in range(len(participants)) if j != jw]
    cons = np.nanmedian(Mtx[:, others], axis=1)
    valid = ~np.isnan(Mtx[:, jw]) & ~np.isnan(cons)
    flips = int(np.sum(np.sign(Mtx[valid, jw]) != np.sign(cons[valid])))
    n_dir = int(valid.sum())
    p_binom = scipy_stats.binomtest(flips, n_dir, 0.5, alternative="greater").pvalue
    ax.set_xlabel(f"Sign-flip test, {LEFTY} vs right-handers' consensus:\n"
                  f"{flips}/{n_dir} directions opposite, binomial p={p_binom:.3f} {sig_star(p_binom)}",
                  fontsize=8.5)
    ax.set_title("(a) Signed bulge by direction", fontsize=11, fontweight="bold")
    note("bulge sign-flip (P15)", f"{flips}/{n_dir} directions opposite the right-hander "
         f"consensus, one-sided binomial p={p_binom:.4f}")

    # (b) median arc center per participant, an estimate of the wrist pivot
    ax = axes[1]
    fits = df[df["radius"].notna() & (df["radius"] < 400)]
    draw_canvas(ax, ref_cal)
    pivots = {}
    for p in participants:
        f = fits[fits.subject == p]
        if len(f) < 5:
            continue
        px, py = f["cx"].median(), f["cy"].median()
        pivots[p] = (px, py, len(f))
        c = RED if p == LEFTY else BLUE
        ax.plot(px, py, "*" if p == LEFTY else "o", color=c, ms=14 if p == LEFTY else 9,
                mec="white", mew=0.8, zorder=5)
    names = list(pivots.keys())
    pxs = np.array([pivots[p][0] for p in names]); pys = np.array([pivots[p][1] for p in names])
    c0x, c0y = pxs.mean(), pys.mean()
    ang = np.arctan2(pys - c0y, pxs - c0x)
    order = np.argsort(ang)
    for rank, idx in enumerate(order):
        a = ang[order[0]] + rank * 2 * np.pi / len(names)
        lx, ly = c0x + 62 * np.cos(a), c0y + 62 * np.sin(a)
        p = names[idx]
        c = RED if p == LEFTY else BLUE
        ax.plot([pxs[idx], lx], [pys[idx], ly], "-", color="#bbb", lw=0.7, zorder=2)
        ax.text(lx, ly, plab(p), fontsize=8, color=c, ha="center", va="center", zorder=6,
                fontweight="bold" if p == LEFTY else "normal",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.2))
    xs = [v[0] for v in pivots.values()]; ys = [v[1] for v in pivots.values()]
    ax.set_xlim(min(-15, min(xs) - 20), max(MM + 15, max(xs) + 40))
    ax.set_ylim(max(MMY + 15, max(ys) + 25), min(-15, min(ys) - 20))
    ax.set_title("(b) Estimated wrist pivot (median arc centre)", fontsize=11, fontweight="bold")
    note("wrist pivots (mm)", "; ".join(f"{p}: ({v[0]:.0f}, {v[1]:.0f}) mm from {v[2]} arcs"
                                        for p, v in pivots.items()))

    # (c) fitted arc radius per participant (strokes bowed by more than 1 mm, radius < 400 mm)
    ax = axes[2]
    data = [fits[fits.subject == p]["radius"].values for p in participants]
    bp = ax.boxplot(data, positions=range(len(participants)), widths=0.55,
                    showfliers=False, patch_artist=True)
    rng = np.random.default_rng(42)
    for k, (p, v) in enumerate(zip(participants, data)):
        c = RED if p == LEFTY else BLUE
        bp["boxes"][k].set(facecolor=c, alpha=0.35)
        bp["medians"][k].set(color="#222", lw=1.6)
        ax.plot(k + rng.uniform(-0.16, 0.16, len(v)), v, ".", color=GREY, ms=2.5,
                alpha=0.45, zorder=1)
        ax.text(k, np.median(v) + 12, f"{np.median(v):.0f}", ha="center",
                fontsize=7.5, color="#222")
    ax.set_xticks(range(len(participants)))
    ax.set_xticklabels([plab(p) for p in participants], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("fitted arc radius (mm)")
    ax.set_title("(c) Arc radius = effective lever arm", fontsize=11, fontweight="bold")
    med_r = float(fits["radius"].median())
    stats_box(ax, f"overall median radius = {med_r:.0f} mm\n"
                  f"(n={len(fits)} arcs, |bulge|>1 mm, r<400 mm)", loc="upper")
    ax.spines[["top", "right"]].set_visible(False)
    note("median arc radius", f"{med_r:.0f} mm overall; per participant "
         + ", ".join(f"{p} {np.median(v):.0f}" for p, v in zip(participants, data)))

    fig.suptitle("Stroke curvature: the wrist-pivot signature", fontsize=14, fontweight="bold")
    save(fig, "ps_01_arc_wrist_pivot.png",
         f"(a) Mean signed perpendicular bulge of the leg-of-interest in its chord frame "
         f"(+ = left of travel); tested prediction: the left-hander's ({LEFTY}) column should flip "
         f"sign vs the right-handers' per-direction consensus; observed {flips}/{n_dir} flipped, "
         f"binomial p={p_binom:.3f}. (b) Kasa circle fits to arced strokes (|bulge|>1 mm, "
         f"radius<400 mm); each marker = a participant's median arc centre, an estimate of the wrist/forearm "
         f"anchor; a left-hander's pivot should sit on the opposite side; observed: {LEFTY}'s "
         f"pivot x={pivots[LEFTY][0]:.0f} mm is the leftmost "
         f"(right-handers {min(v[0] for p, v in pivots.items() if p != LEFTY):.0f}-"
         f"{max(v[0] for p, v in pivots.items() if p != LEFTY):.0f} mm). Grey dots = 3x3 target "
         f"grid (one participant's calibration); rectangle = iPad canvas ({MM:.0f} x {MMY:.0f} mm), "
         f"y down as on screen. (c) Fitted radii = effective lever arm; overall median "
         f"{med_r:.0f} mm. n={df['subject'].nunique()} participants, {len(df)} validated gestures.")
    return flips, n_dir, p_binom, pivots, med_r


def fig_ps04(df, recs):
    """Identify the participant from one two-stroke touch path, folds grouped by session (ps_04)."""
    two_idx = df.index[df["stroke"] == "two"].values
    feat_names = [f"path[{i}]{c}" for i in range(N_RESAMPLE) for c in ("x", "y")] + \
                 ["duration", "path_length", "straightness", "mean_speed", "peak_speed",
                  "bulge", "SPARC"]
    X, y_lab, groups = [], [], []
    for i in two_idx:
        r = df.loc[i]
        if not np.isfinite(r["sparc"]):
            continue
        xc, yc = recs[i]["cf"]
        X.append(np.concatenate([np.column_stack([xc, yc]).ravel(),
                                 [r.dur_ms, r.path_len, r.straightness, r.mean_speed,
                                  r.peak_speed, r.bulge, r.sparc]]))
        y_lab.append(r.subject); groups.append(r.session)
    X = np.array(X); groups = np.array(groups)
    le = LabelEncoder(); y = le.fit_transform(y_lab)
    classes = list(le.classes_)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    yp = np.zeros_like(y)
    for tr, te in sgkf.split(X, y, groups):
        missing = set(y[te]) - set(y[tr])
        if missing:
            print(f"  WARNING: fold lacks training data for class(es) {missing}")
        m = Pipeline([("s", StandardScaler()),
                      ("c", ExtraTreesClassifier(500, class_weight="balanced",
                                                 random_state=42, n_jobs=-1))])
        m.fit(X[tr], y[tr])
        yp[te] = m.predict(X[te])
    acc = float(np.mean(yp == y))
    cm = confusion_matrix(y, yp)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    recall = np.diag(cmn)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6))
    fig.subplots_adjust(wspace=0.36, top=0.86)

    ax = axes[0]
    bars_x = np.arange(len(classes) + 1)
    vals = [acc] + list(recall)
    cols = [GREEN] + [RED if c == LEFTY else BLUE for c in classes]
    ax.bar(bars_x, vals, color=cols, alpha=0.85, width=0.65)
    ax.axhline(1 / len(classes), color=GREY, ls="--", lw=1.2)
    ax.text(len(classes) + 0.45, 1 / len(classes) + 0.012, f"chance = {1/len(classes):.3f}",
            fontsize=8, color="#444", ha="right")
    for xb, v in zip(bars_x, vals):
        ax.text(xb, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(bars_x)
    ax.set_xticklabels(["OVERALL"] + [plab(c) for c in classes], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("accuracy / recall"); ax.set_ylim(0, 1.05)
    ax.set_title("(a) Who drew this stroke?", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([plab(c) for c in classes], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels([plab(c) for c in classes], fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.5 else "#222")
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("(b) Confusion (row-normalised)", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02).ax.tick_params(labelsize=7)

    ax = axes[2]
    full = Pipeline([("s", StandardScaler()),
                     ("c", ExtraTreesClassifier(500, class_weight="balanced",
                                                random_state=42, n_jobs=-1))]).fit(X, y)
    imp = full.named_steps["c"].feature_importances_
    top = np.argsort(imp)[::-1][:12]
    ax.barh(range(len(top))[::-1], imp[top], color=GREEN, alpha=0.85)
    ax.set_yticks(range(len(top))[::-1])
    ax.set_yticklabels([feat_names[i] for i in top], fontsize=8)
    ax.set_xlabel("ExtraTrees importance")
    ax.set_title("(c) Top-12 features", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Participant identification from the touch path alone", fontsize=14, fontweight="bold")
    save(fig, "ps_04_identity.png",
         f"Participant identification from one two-stroke touch path: 32-point chord-frame path "
         f"(scale-preserved, 64 values) plus duration, path length, straightness, mean and peak "
         f"speed, signed bulge and SPARC (n={len(y)} strokes). StandardScaler and "
         f"ExtraTrees(500, balanced) in five folds grouped by session (StratifiedGroupKFold), so "
         f"no session is in both training and test data. Accuracy {acc:.1%}, chance "
         f"{1/len(classes):.1%}.")
    note("identity accuracy", f"{acc:.1%} (chance {1/len(classes):.1%}); per-class recall "
         + ", ".join(f"{c} {r:.2f}" for c, r in zip(classes, recall)))
    return acc, dict(zip(classes, recall))


def write_readme():
    lines = ["# Touch-path shape: arc radius and identification", "",
             "Generated from the figure captions by `python3 path_shape.py`.", "",
             "x is scaled by 285 mm (canvas width) and y by 213.6 mm (canvas height, "
             "285 x 1024 / 1366) because normalized_y is relative to the canvas height; this "
             "keeps distances isotropic for the circle fits and signed bulges.", ""]
    for name in sorted(CAPS):
        lines += [f"## {name}", "", CAPS[name], ""]
    with open(os.path.join(OUTDIR, "PATHSHAPE_README.md"), "w") as f:
        f.write("\n".join(lines))
    print("  saved PATHSHAPE_README.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    args = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    print("Touch-path shape: arc radius and identification")
    df, recs, val, pairs, ref_cal = load_pathshape(args.data)
    fig_ps01(df, ref_cal)
    fig_ps04(df, recs)
    write_readme()

    print("\nSummary:")
    for label, text in SUMMARY:
        print(f"  {label}: {text}")
    print(f"\nDone. 2 figures + PATHSHAPE_README.md in {OUTDIR}/")


if __name__ == "__main__":
    main()
