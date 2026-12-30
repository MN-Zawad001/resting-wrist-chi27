#!/usr/bin/env python3
"""Within-participant accuracy when only the first 25, 50, 75 or 100% of the IMU window is available.

Section 5.6 para 1; Table 3 row 16; Fig. 8b (46.6%, 66.1%, 70.9%, 71.8%). Random-convolution
classifier with 5,000 kernels on the within-participant folds. Reads the tensor cache and the fold
file; writes results/prefix_accuracy/early_prediction.csv. Run: python3 prefix_accuracy.py
"""

import _setup  # noqa: F401
import os
import sys

import numpy as np
import pandas as pd

import paths
import harness as ca
import models_rocket as mrk

OUT = paths.out_dir("results", "prefix_accuracy")
NK = 5000


def rocket_fold_acc(X, y_all, f):
    p = mrk.fit_predict_rocket(X[f["train"]], y_all[f["train"]],
                               X[f["test"]], 8, num_kernels=NK)
    return float((p.argmax(1) == y_all[f["test"]]).mean())


def early_prediction(X10, y_all, folds):
    rows = []
    for frac in [0.25, 0.5, 0.75, 1.0]:
        if frac == 1.0:
            Xf = X10
        else:
            # keep the first fraction of each channel and stretch it back to N_T samples;
            # the log-duration channel is scaled to the shorter window
            k = max(9, int(round(ca.N_T * frac)))
            Xf = X10.copy()
            trunc = X10[:, :, :k]
            src = np.linspace(0, 1, k)
            dst = np.linspace(0, 1, ca.N_T)
            for c in range(9):
                Xf[:, c] = np.apply_along_axis(
                    lambda v: np.interp(dst, src, v), 1, trunc[:, c])
            dur = np.expm1(X10[:, 9, 0]) * frac
            Xf[:, 9] = np.log1p(dur)[:, None]
        for f in [f for f in folds if f["eval"] == "within"]:
            acc = rocket_fold_acc(Xf, y_all, f)
            rows.append(dict(frac=frac, subject=f["subject"],
                             fold=f["fold_id"], acc=acc))
        print(f"  early-pred frac={frac} done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "early_prediction.csv"),
                              index=False)


def main():
    X10, fdf, meta, fp = ca.load_or_build_cache()
    folds, fh = ca.load_or_build_folds(meta)
    le = ca.label_encoder(fdf)
    y_all = le.transform(fdf["target"])
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "early"):
        early_prediction(X10, y_all, folds)
    print(f"suite extras -> {OUT}")


if __name__ == "__main__":
    main()
