#!/usr/bin/env python3
"""Readouts of the saved eight-way predictions: four-cardinal choice and confidence gating.

Section 5.2 para 5; Table 3 row 13 (97.7% with the choice restricted to the four cardinal
directions; 92% accuracy at 60% coverage). Reads the validation-weighted blend predictions
(no retraining); writes framings_summary.csv and gating_table.csv to results/readout_framings/.
Run: python3 readout_framings.py
"""

import _setup  # noqa: F401
import os

import numpy as np
import pandas as pd

import paths
import harness as ca

OUT = paths.out_dir("results", "readout_framings")
CARDINALS = ["N", "E", "S", "W"]
COVERAGES = [1.00, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50]
VARIANTS = [
    ("a3-incept+valblend", "InceptionTime (val-weighted)",
     ["within_vblend", "enroll_vblend"]),
]


def load_pred(variant, model, eval_name):
    """Saved prediction record for one variant, model and evaluation, or None if missing."""
    slug = f"{variant}__{model}__{eval_name}".replace(" ", "_").replace("|", "-").replace("/", "-")
    p = os.path.join(ca.dirs()["pred"], f"{slug}.npz")
    if not os.path.exists(p):
        return None
    return dict(np.load(p, allow_pickle=False))


def per_subject_mean(d, mask=None):
    """Mean over participants of per-participant accuracy, with its 95% CI and the stroke count."""
    subj = d["subject"].astype(str)
    ok = np.ones(len(subj), bool) if mask is None else mask
    vals = []
    for s in sorted(set(subj)):
        m = (subj == s) & ok
        if m.sum() > 0:
            vals.append((d["y_true"][m] == d["y_pred"][m]).mean())
    return ca.igp.mean_ci(vals) + (int(ok.sum()),)


def gating_rows(d, variant, model, eval_name):
    """Accuracy on the most confident strokes at each coverage, pooled and per participant."""
    rows = []
    conf, correct = d["conf"], (d["y_true"] == d["y_pred"]).astype(float)
    subj = d["subject"].astype(str)
    order = np.argsort(-conf)
    for cov in COVERAGES:
        k = max(1, int(round(cov * len(conf))))
        pooled = correct[order[:k]].mean() * 100
        # mean_acc uses a separate confidence threshold for each participant
        vals = []
        for s in sorted(set(subj)):
            m = subj == s
            o = np.argsort(-conf[m])
            ks = max(1, int(round(cov * m.sum())))
            vals.append(correct[m][o[:ks]].mean())
        mm, lo, hi = ca.igp.mean_ci(vals)
        rows.append(dict(variant=variant, model=model, eval=eval_name,
                         coverage=int(cov * 100),
                         pooled_acc=round(pooled, 2),
                         mean_acc=round(mm * 100, 2),
                         ci_lo=round(lo * 100, 2), ci_hi=round(hi * 100, 2),
                         n_kept=k))
    best_cov = 0.0
    for k in range(len(conf), 0, -1):
        if correct[order[:k]].mean() >= 0.85:
            best_cov = k / len(conf)
            break
    best_cov_subj = 0.0
    for cov in np.arange(1.0, 0.04, -0.01):
        vals = []
        for s in sorted(set(subj)):
            m = subj == s
            o = np.argsort(-conf[m])
            ks = max(1, int(round(cov * m.sum())))
            vals.append(correct[m][o[:ks]].mean())
        if np.mean(vals) >= 0.85:
            best_cov_subj = cov
            break
    return rows, best_cov * 100, best_cov_subj * 100


def main():
    le_classes = None
    frames, gates = [], []
    for variant, model, evals in VARIANTS:
        for ev in evals:
            d = load_pred(variant, model, ev)
            if d is None:
                continue
            le_classes = [str(c) for c in d["classes"]]
            y, p, subj = d["y_true"], d["y_pred"], d["subject"].astype(str)
            one = d["onestroke"].astype(bool)
            card_ids = [le_classes.index(c) for c in CARDINALS]
            is_card = np.isin(y, card_ids)

            m, lo, hi, n = per_subject_mean(d)
            frames.append(dict(framing="full 8-way", variant=variant, eval=ev,
                               mean_acc=round(m * 100, 2), ci_lo=round(lo * 100, 2),
                               ci_hi=round(hi * 100, 2), n_trials=n, chance=12.5))
            m, lo, hi, n = per_subject_mean(d, is_card)
            frames.append(dict(framing="cardinal subset (8-way)", variant=variant,
                               eval=ev, mean_acc=round(m * 100, 2),
                               ci_lo=round(lo * 100, 2), ci_hi=round(hi * 100, 2),
                               n_trials=n, chance=12.5))
            m, lo, hi, n = per_subject_mean(d, ~is_card)
            frames.append(dict(framing="diagonal subset (8-way)", variant=variant,
                               eval=ev, mean_acc=round(m * 100, 2),
                               ci_lo=round(lo * 100, 2), ci_hi=round(hi * 100, 2),
                               n_trials=n, chance=12.5))
            # four-way choice on cardinal-labeled strokes: argmax over the four cardinal classes only
            proba = d["proba"]
            p4 = proba[:, card_ids]
            pred4 = np.asarray(card_ids)[p4.argmax(1)]
            d4 = dict(d, y_pred=pred4)
            m, lo, hi, n = per_subject_mean(d4, is_card)
            frames.append(dict(framing="cardinal 4-way restricted", variant=variant,
                               eval=ev, mean_acc=round(m * 100, 2),
                               ci_lo=round(lo * 100, 2), ci_hi=round(hi * 100, 2),
                               n_trials=n, chance=25.0))
            for name, msk in (("one-stroke", one), ("two-stroke", ~one)):
                m, lo, hi, n = per_subject_mean(d, msk)
                frames.append(dict(framing=name, variant=variant, eval=ev,
                                   mean_acc=round(m * 100, 2),
                                   ci_lo=round(lo * 100, 2),
                                   ci_hi=round(hi * 100, 2), n_trials=n,
                                   chance=12.5))
            rows, cov85, cov85s = gating_rows(d, variant, model, ev)
            gates.extend(rows)
            frames.append(dict(framing="max coverage @ >=85% (pooled thresh)",
                               variant=variant, eval=ev, mean_acc=85.0,
                               ci_lo=np.nan, ci_hi=np.nan,
                               n_trials=len(y), chance=np.nan,
                               coverage_pct=round(cov85, 1)))
            frames.append(dict(framing="max coverage @ >=85% (per-subject thresh)",
                               variant=variant, eval=ev, mean_acc=85.0,
                               ci_lo=np.nan, ci_hi=np.nan,
                               n_trials=len(y), chance=np.nan,
                               coverage_pct=round(cov85s, 1)))

    fdf = pd.DataFrame(frames)
    gdf = pd.DataFrame(gates)
    fdf.to_csv(os.path.join(OUT, "framings_summary.csv"), index=False)
    gdf.to_csv(os.path.join(OUT, "gating_table.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\n=== FRAMINGS (mean across subjects [95% CI]) ===")
    for ev in fdf["eval"].unique():
        print(f"\n-- eval: {ev} --")
        sub = fdf[fdf["eval"] == ev]
        for _, r in sub.iterrows():
            cov = f"  coverage={r.get('coverage_pct', np.nan):.0f}%" \
                if pd.notna(r.get("coverage_pct", np.nan)) else ""
            print(f"  {r['variant']:16s} {r['framing']:38s} "
                  f"{r['mean_acc']:6.2f}% [{r['ci_lo']:5.1f}-{r['ci_hi']:5.1f}]"
                  f" (n={r['n_trials']}){cov}")
    print("\n=== GATING (accuracy at coverage; per-subject thresholds) ===")
    for (v, ev), sub in gdf.groupby(["variant", "eval"]):
        line = "  ".join(f"{int(r['coverage']):3d}%:{r['mean_acc']:5.1f}%"
                         for _, r in sub.iterrows())
        print(f"  {v:16s} {ev:9s} {line}")
    print(f"\nSaved -> framings_summary.csv, gating_table.csv")


if __name__ == "__main__":
    main()
