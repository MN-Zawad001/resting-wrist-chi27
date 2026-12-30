#!/usr/bin/env python3
"""Along-track and cross-track components of endpoint error (Section 5.2, para 3; Table 3, rows 2 and 6).

No model is fitted: reads a1_continuous_predictions.csv (continuous_decoders.py, session-grouped)
and a2_lopo_predictions.csv (continuous_lopo.py, unseen participant). With d the drawn displacement,
u = d/|d| and e the decoded minus drawn endpoint, along = e.u and cross = e x u. Writes
a3_endpoint_decomposition.csv to outputs/results/endpoint_decomposition: python3 endpoint_decomposition.py
"""
import _setup  # noqa: F401
import os

import numpy as np
import pandas as pd

import helpers as rc
import paths

A1 = pd.read_csv(os.path.join(paths.out_dir("results", "continuous_decoders"),
                              "a1_continuous_predictions.csv"))
A2P = os.path.join(paths.out_dir("results", "continuous_lopo"), "a2_lopo_predictions.csv")
A2 = pd.read_csv(A2P) if os.path.exists(A2P) else None
if A2 is not None:
    assert (A1["gesture_id"].values == A2["gesture_id"].values).all()

models = {
    "E: 19 mm model (session-grouped)": (A1["px_rf"].values, A1["py_rf"].values),
}
if A2 is not None:
    models["L: 19 mm estimator under leave-one-participant-out"] = (A2["px_lopo"].values,
                                                                    A2["py_lopo"].values)
dx, dy = A1["dx_mm"].values, A1["dy_mm"].values
subj_all = A1["subject"].values

rows = []

for name, (px, py) in models.items():
    m = np.isfinite(px) & np.isfinite(py)
    sx, sy, qx, qy = dx[m], dy[m], px[m], py[m]
    sub = subj_all[m]
    L = np.hypot(sx, sy)
    ux, uy = sx / L, sy / L
    ex, ey = qx - sx, qy - sy
    along = ex * ux + ey * uy
    cross = -ex * uy + ey * ux
    err = np.hypot(ex, ey)
    assert np.allclose(err ** 2, along ** 2 + cross ** 2)
    dec_len = np.hypot(qx, qy)

    def put(q, vals, stat="median", pooled_only=False, note=""):
        if stat == "median":
            r, _ = rc.summarize(vals, sub, q)
            rows.append(dict(model=name, n_strokes=int(m.sum()), quantity=q,
                             stroke_pooled=r["pooled_median"], pooled_ci_lo=r["pooled_ci_lo"],
                             pooled_ci_hi=r["pooled_ci_hi"],
                             participant_median=r["participant_median"],
                             participant_ci_lo=r["participant_median_ci_lo"],
                             participant_ci_hi=r["participant_median_ci_hi"], note=note))
        else:
            v, lo, hi = rc.pooled_median_ci(vals, sub, stat=np.mean)
            rows.append(dict(model=name, n_strokes=int(m.sum()), quantity=q, stroke_pooled=v,
                             pooled_ci_lo=lo, pooled_ci_hi=hi, note=note))

    put("endpoint error |e| (mm), median", err)
    put("|along-track| (mm), median", np.abs(along))
    put("|cross-track| (mm), median", np.abs(cross))
    put("signed along-track (mm), median (bias; <0 = too short)", along)
    put("decoded length / drawn length, median ratio", dec_len / L)
    print(f"done {name}", flush=True)

D = pd.DataFrame(rows)
D.to_csv(os.path.join(paths.out_dir("results", "endpoint_decomposition"),
                      "a3_endpoint_decomposition.csv"), index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 80)
for name in models:
    print("\n==", name)
    print(D[D.model == name].drop(columns=["model", "note"]).round(3).to_string(index=False))
