#!/usr/bin/env python3
"""Polar endpoint decoder: learned bearing times a learned stroke length (Section 5.2, para 3; Table 3, row 3).

Bearing is pred_ang_rf from continuous_decoders.py; length is one 300-tree forest on the same features
and session-grouped folds. Writes a3b_polar_decoder.csv and a3b_polar_predictions.csv to
outputs/results/polar_decoder: python3 polar_decoder.py
"""
import _setup  # noqa: F401
import os, time
import numpy as np, pandas as pd
import helpers as rc
import paths
OUT = paths.out_dir("results", "polar_decoder")
t0 = time.time()
A1 = pd.read_csv(os.path.join(paths.out_dir("results", "continuous_decoders"), "a1_continuous_predictions.csv"))
X10, fdf, meta, fp = rc.load_cache()
X, cols = rc.igp.xy(fdf)
gid = fdf["gesture_id"].values
pos = {g: i for i, g in enumerate(gid)}
idx = np.array([pos[g] for g in A1["gesture_id"].values])
X = X[idx]; sess = fdf["session"].values[idx]
assert (fdf["gesture_id"].values[idx] == A1["gesture_id"].values).all()
dx, dy = A1["dx_mm"].values, A1["dy_mm"].values
L = np.hypot(dx, dy)
splits = rc.session_splits(X, sess)
Lhat = np.full(len(L), np.nan)
for tr, te in splits:
    m = rc.rf_pipe(300).fit(X[tr], L[tr]); Lhat[te] = m.predict(X[te])
print(f"[{time.time()-t0:5.0f}s] length RF done", flush=True)
th = np.radians(A1["pred_ang_rf"].values)            # bearing in the normalized tablet frame
ux, uy = rc.MMX * np.cos(th), rc.MMY * np.sin(th)     # direction mapped to the mm frame
n = np.hypot(ux, uy); ux, uy = ux / n, uy / n
px, py = Lhat * ux, Lhat * uy
ex, ey = px - dx, py - dy
u_x, u_y = dx / L, dy / L
along = ex * u_x + ey * u_y; cross = ex * u_y - ey * u_x
err = np.hypot(ex, ey); subj = A1["subject"].values; tgt = A1["target"].values
rows = []
def add(q, v):
    m, lo, hi = rc.pooled_median_ci(v, subj)
    rows.append(dict(quantity=q, pooled_median=m, ci_lo=lo, ci_hi=hi))
add("endpoint error |e| (mm), polar decoder", err)
add("|along-track| (mm), polar", np.abs(along))
add("|cross-track| (mm), polar", np.abs(cross))
add("decoded length / drawn length, polar", Lhat / L)
# within-direction length correlation: per participant, both lengths centered on each
# direction's mean, then the mean of the 16 r values
rs = []
for s in np.unique(subj):
    mm = subj == s
    g = pd.DataFrame(dict(t=tgt[mm], a=L[mm], b=Lhat[mm]))
    ra = g["a"] - g.groupby("t")["a"].transform("mean"); rb = g["b"] - g.groupby("t")["b"].transform("mean")
    rs.append(float(np.corrcoef(ra, rb)[0, 1]))
rs = np.array(rs); rng = np.random.default_rng(rc.SEED_BOOT)
bs = rs[rng.integers(0, len(rs), (rc.B_BOOT, len(rs)))].mean(1)
rows.append(dict(quantity="within-direction amplitude r (mean of 16), polar", pooled_median=rs.mean(),
                 ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
out = pd.DataFrame(rows); out.to_csv(os.path.join(OUT, "a3b_polar_decoder.csv"), index=False)
pd.DataFrame(dict(gesture_id=A1["gesture_id"], L=L, Lhat=Lhat, px_polar=px, py_polar=py,
                  along=along, cross=cross)).to_csv(os.path.join(OUT, "a3b_polar_predictions.csv"), index=False)
print(out.to_string(), flush=True); print(f"done in {time.time()-t0:.0f}s")
