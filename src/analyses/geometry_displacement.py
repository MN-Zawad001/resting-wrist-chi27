#!/usr/bin/env python3
"""Geometry-only displacement decoder (Section 5.2, para 3; Table 3, row 8).

A participant-specific 2 x 2 linear map from integrated gyroscope y and z rotation to the
drawn displacement, fitted on the participant's other sessions. Reads the feature cache and
continuous_decoders.py's a1_continuous_predictions.csv; writes a1_geometry_displacement_variants.csv
to outputs/results/geometry_displacement: python3 geometry_displacement.py
"""
import _setup  # noqa: F401
import os

import numpy as np
import pandas as pd

import helpers as rc
import paths

X10, fdf, meta, fp = rc.load_cache()
P = pd.read_csv(os.path.join(paths.out_dir("results", "continuous_decoders"),
                             "a1_continuous_predictions.csv"))
assert (P["gesture_id"].values == fdf["gesture_id"].values).all()
subj, sess = P["subject"].values, P["session"].values
dx, dy = P["dx_mm"].values, P["dy_mm"].values
gy = fdf["gyro_y_netrot"].values.astype(float)
gz = fdf["gyro_z_netrot"].values.astype(float)


def loso_fit(design, leaky=False):
    """Least squares per participant, leaving out the tested session; returns px, py."""
    px, py = np.full(len(dx), np.nan), np.full(len(dy), np.nan)
    for s in np.unique(subj):
        ms = subj == s
        for se in np.unique(sess[ms]):
            te = ms & (sess == se)
            tr = ms if leaky else (ms & (sess != se))
            A = design(tr)
            cx = np.linalg.lstsq(A, dx[tr], rcond=None)[0]
            cy = np.linalg.lstsq(A, dy[tr], rcond=None)[0]
            B = design(te)
            px[te], py[te] = B @ cx, B @ cy
    return px, py


rows = []


def rec(name, px, py, note=""):
    err = np.hypot(px - dx, py - dy)
    m, lo, hi = rc.pooled_median_ci(err, subj)
    rows.append(dict(variant=name, pooled_median_mm=m, ci_lo=lo, ci_hi=hi,
                     participant_median_mm=float(np.median(pd.Series(err).groupby(subj).median())),
                     note=note))
    print(f"{name:70s} {m:6.2f} [{lo:5.2f}, {hi:5.2f}]", flush=True)


rec("2x2 map on (gy, gz), no intercept", *loso_fit(lambda m: np.c_[gy[m], gz[m]]))
pd.DataFrame(rows).to_csv(os.path.join(paths.out_dir("results", "geometry_displacement"),
                                       "a1_geometry_displacement_variants.csv"), index=False)
