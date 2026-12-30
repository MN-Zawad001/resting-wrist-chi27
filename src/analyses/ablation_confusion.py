#!/usr/bin/env python3
"""Wilcoxon test of the sensor ablation and the share of errors in an adjacent direction sector.

Section 3.2 para 2 (gyroscope only vs accelerometer only, W = 0, p < .001); Section 5.2 para 5,
Table 3 row 13 and Section 6.4 (94.7% of errors fall in an adjacent 45 deg sector). Reads
results/ablation_transfer/ablation.csv and the validation-weighted blend predictions; writes
results/ablation_confusion/paper_stats_a3.md. Run: python3 ablation_confusion.py
"""

import _setup  # noqa: F401
import os

import numpy as np
import pandas as pd
from scipy import stats

import paths
import readout_framings as fa

CURVES = paths.out_dir("results", "ablation_transfer")
OUT = paths.out_dir("results", "ablation_confusion")
SECTORS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

WINNER = ('a3-incept+valblend', 'InceptionTime (val-weighted)', 'within_vblend')
STATS = []


def res_A_ablation():
    """Paired Wilcoxon over participants: gyroscope-only vs accelerometer-only accuracy."""
    p = os.path.join(CURVES, "ablation.csv")
    if not os.path.exists(p):
        return False
    df = pd.read_csv(p)
    per = df.groupby(["subject", "subset"])["acc"].mean().reset_index()
    g = per[per["subset"] == "gyro-only"].set_index("subject")["acc"]
    a = per[per["subset"] == "acc-only"].set_index("subject")["acc"]
    stat, pv = stats.wilcoxon(g.values, a.reindex(g.index).values)
    STATS.append(("ablation gyro vs acc (Wilcoxon, n=16)",
                  f"gyro {g.mean()*100:.1f} vs acc {a.mean()*100:.1f}, W={stat:.0f}, p={pv:.4f}"))
    return True


def confusion_fig(d):
    """Percentage of misclassified strokes predicted one sector (45 deg) away from the true direction."""
    classes = [str(c) for c in d["classes"]]
    idx = [classes.index(c) for c in SECTORS]
    remap = {old: new for new, old in enumerate(idx)}
    n = 8
    cm = np.zeros((n, n))
    for t, p in zip(d["y_true"], d["y_pred"]):
        cm[remap[int(t)], remap[int(p)]] += 1
    err = cm.copy(); np.fill_diagonal(err, 0)
    total_err = err.sum()
    near = sum(err[i, j] for i in range(n) for j in range(n)
               if min((i - j) % n, (j - i) % n) == 1)
    return near / total_err * 100 if total_err else np.nan


def main():
    d_win = fa.load_pred(*WINNER)
    ok_ab = res_A_ablation()
    if d_win is not None:
        near = confusion_fig(d_win)
        STATS.append(("near-miss share",
                      f"{near:.1f}% of errors are ±45° adjacent"))

    lines = ["# Sensor ablation and confusion statistics\n"]
    for name, val in STATS:
        lines.append(f"* **{name}**: {val}")
    missing = [n for n, ok in [("ablation", ok_ab)] if not ok]
    if missing:
        lines.append(f"\n_Skipped (inputs missing): {missing}; run "
                     f"ablation_transfer.py then rerun this script._")
    open(os.path.join(OUT, "paper_stats_a3.md"), "w").write("\n".join(lines) + "\n")
    print(f"\nstats -> {OUT}/paper_stats_a3.md")


if __name__ == "__main__":
    main()
