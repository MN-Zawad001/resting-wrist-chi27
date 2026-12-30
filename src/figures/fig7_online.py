#!/usr/bin/env python3
"""Figure 7 (res_C_online.png): online personalization in replay order (Section 5.4).

(a) Rolling 40-stroke mean accuracy of the frozen and online policies, averaged over participants;
(b) last-quarter accuracy per participant, frozen vs online. Reads online_personalization_v2s_results.csv
(online_personalization.py) and writes outputs/figures/res_C_online.png unless other paths are given:
python3 fig7_online.py [RESULTS_CSV] [OUT_PNG]
"""
import _setup  # noqa: F401
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import paths  # noqa: E402

CSV = os.path.join(paths.out_dir("results", "online_personalization"), "online_personalization_v2s_results.csv")
OUT = os.path.join(paths.out_dir("figures"), "res_C_online.png")
C = dict(blue="#2a78d6", red="#e34948", ink="#0b0b0b", ink2="#52514e", muted="#898781",
         grid="#e1e0d9", surface="#fcfcfb", baseline="#c3c2b7")
plt.rcParams.update({
    "figure.facecolor": C["surface"], "axes.facecolor": C["surface"],
    "savefig.facecolor": C["surface"], "axes.edgecolor": C["baseline"],
    "axes.labelcolor": C["ink2"], "text.color": C["ink"],
    "xtick.color": C["muted"], "ytick.color": C["muted"],
    "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150})


def main(csv, out):
    df = pd.read_csv(csv)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax = axes[0]
    W = 40
    for policy, col, lab in [("static", C["muted"], "frozen cross-participant model"),
                             ("online", C["blue"], "online personalization")]:
        curves = []
        for s, sub in df[df["policy"] == policy].groupby("subject"):
            c = sub.sort_values("trial_seq")["correct"].rolling(W, min_periods=10).mean()
            curves.append(c.values)
        L = min(len(c) for c in curves)
        m = np.nanmean([c[:L] for c in curves], axis=0) * 100
        ax.plot(np.arange(L), m, color=col, lw=2, label=lab)
    ax.set_xlabel("Strokes seen (replay order)")
    ax.set_ylabel(f"Accuracy, rolling {W}-stroke mean (%)")
    ax.set_title("(a) Prequential test-then-train: predict first, learn after", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left")  # at lower right it would cover the frozen curve
    ax = axes[1]
    rows = []
    for s, sub in df.groupby("subject"):
        r = {}
        for policy in ["static", "online"]:
            pp = sub[sub["policy"] == policy]
            npp = len(pp)
            r[policy] = pp.iloc[-(npp // 4):]["correct"].mean() * 100
        rows.append((s, r["static"], r["online"]))
    rows.sort(key=lambda t: t[1])
    for s, a, b in rows:
        up = b >= a
        ax.plot([0, 1], [a, b], color=C["blue"] if up else C["red"], lw=1.5, zorder=3)
        ax.scatter([0, 1], [a, b], s=22, color=[C["muted"], C["blue"] if up else C["red"]], zorder=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["frozen", "online"])
    ax.set_ylabel("Last-quarter accuracy (%)")
    ax.set_title("(b) Per-participant change", fontsize=10.5)
    ax.set_xlim(-0.3, 1.3)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print(f"wrote {out}; {len(rows)} participants, all improve: {all(b >= a for _, a, b in rows)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else CSV, sys.argv[2] if len(sys.argv) > 2 else OUT)
