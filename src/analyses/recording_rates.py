#!/usr/bin/env python3
"""Sampling intervals of the watch and tablet logs (Section 3.2; Section 4.1; Appendix A, Recording rates).

Classifies every file in paths.DATA_DIR as a watch, touch or calibration log by its name and pools
the within-trial timestamp differences of each stream. Writes rate_recheck.csv (counts and interval
quantiles only) to outputs/results/recording_rates: python3 recording_rates.py
"""
import _setup  # noqa: F401
import os
import re

import numpy as np
import pandas as pd

import paths

DS = paths.DATA_DIR


def kind_of(name):
    if "Calibration" in name:
        return "calibration"
    if name.endswith("_Touch.csv"):
        return "touch"
    if re.match(r"^F?\d?ConnectGesture_\d{8}_\d{6}_[0-9A-F]{8}\.csv$", name):
        return "watch"
    return "other"


def main():
    rows = []
    for dp, _dn, fn in os.walk(DS, followlinks=True):
        for f in sorted(fn):
            if f == ".DS_Store":
                continue
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, DS)
            k = kind_of(f)
            r = dict(rel_path=rel, kind=k)
            rows.append(r)
    inv = pd.DataFrame(rows)

    out = []
    for k in ("watch", "touch"):
        files = inv[inv.kind == k]["rel_path"].tolist()
        all_dt = []
        for rel in files:
            d = pd.read_csv(os.path.join(DS, rel), comment="#")
            for _, g in d.groupby("trial_index", sort=False):
                all_dt.append(np.diff(g["timestamp_ms"].values))
        a = np.concatenate(all_dt)
        for lab, sel in [("all within-trial diffs", a), ("0 < dt < 500 ms", a[(a > 0) & (a < 500)])]:
            q = np.percentile(sel, [25, 50, 75, 95])
            out.append(dict(stream=k, n_logs=len(files), filter=lab, n_intervals=len(sel),
                            q25_ms=round(q[0], 2), median_ms=round(q[1], 2), q75_ms=round(q[2], 2),
                            p95_ms=round(q[3], 2), rate_hz=round(1000 / q[1], 1),
                            within_10pct=round(float(np.mean(np.abs(sel - q[1]) <= 0.1 * q[1])), 3)))
    rr = pd.DataFrame(out)
    rr.to_csv(os.path.join(paths.out_dir("results", "recording_rates"), "rate_recheck.csv"), index=False)
    print(rr.to_string())


if __name__ == "__main__":
    main()
