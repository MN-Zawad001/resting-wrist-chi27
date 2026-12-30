#!/usr/bin/env python3
"""Summary of the sparse-feedback runs (Table A1; Section 5.4; Table 3, row 11).

Reads results/sparse_feedback/trials_*.csv from sparse_feedback.py and writes, to the same
folder, sparse_feedback_summary.csv (main rows of Table A1),
sparse_feedback_sensitivity_schedule.csv (ranges over three label schedules) and
sparse_feedback_per_participant.csv. Run: python3 sparse_feedback_summary.py
"""

import _setup  # noqa: F401
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

import paths

OUT = paths.out_dir("results", "sparse_feedback")
ORDER = ["full", "k2", "k5", "k10", "p50", "p20", "p10", "implicit90"]
DESC = {"full": "label after every stroke (k=1; paper Sec 5.4)",
        "k2": "label on every 2nd stroke", "k5": "label on every 5th stroke",
        "k10": "label on every 10th stroke",
        "p50": "label on random 50% of strokes",
        "p20": "label on random 20% of strokes",
        "p10": "label on random 10% of strokes",
        "implicit90": "no ground truth; self-training on own prediction if conf >= 0.90"}
N_BOOT = 10_000


def final_quarter(d):
    """Last floor(n/4) strokes in replay order."""
    d = d.sort_values("trial_seq")
    return d.iloc[-(len(d) // 4):]


def boot_ci(per, num_col, den_col, rng):
    """95% interval of a pooled ratio over participant bootstrap resamples."""
    s = per[num_col].values
    c = per[den_col].values
    n = len(per)
    idx = rng.integers(0, n, (N_BOOT, n))
    vals = s[idx].sum(1) / c[idx].sum(1)
    return np.percentile(vals, [2.5, 97.5])


def per_participant(df, cond, mask_rep=0):
    """Labels used, accuracy and final-quarter accuracy of every policy, per participant."""
    out = []
    for s in sorted(df.subject.unique()):
        d = df[df.subject == s]
        on = d[d.policy == "online"]
        r = dict(condition=cond, mask_rep=mask_rep, paper_id=s, subject=s,
                 n_strokes=len(on), labels_used=int(on.updated.sum()),
                 label_fraction=on.updated.mean())
        for pol in ["static", "online", "online_tta", "scratch"]:
            dp = d[d.policy == pol]
            fq = final_quarter(dp)
            r[f"{pol}_n_correct"] = int(dp.correct.sum())
            r[f"{pol}_acc"] = dp.correct.mean() * 100
            r[f"{pol}_fq_n"] = len(fq)
            r[f"{pol}_fq_n_correct"] = int(fq.correct.sum())
            r[f"{pol}_fq_acc"] = fq.correct.mean() * 100
        r["gain_pp"] = r["online_acc"] - r["static_acc"]
        r["fq_gain_pp"] = r["online_fq_acc"] - r["static_fq_acc"]
        r["beats_static"] = int(r["online_acc"] > r["static_acc"])
        r["ties_static"] = int(r["online_acc"] == r["static_acc"])
        u = on[on.updated == 1]
        r["pseudo_label_precision"] = (u.label_used_correct.mean() * 100
                                       if cond == "implicit90" and len(u) else np.nan)
        out.append(r)
    return out


def check_static(df, cond):
    """The static model is never updated, so its predictions must match across runs."""
    global static_ref
    st = df[df.policy == "static"].sort_values(["subject", "trial_seq"])
    st = st[["subject", "trial_seq", "correct", "conf"]].reset_index(drop=True)
    if static_ref is None:
        static_ref = st
    else:
        assert st.equals(static_ref), f"static policy differs in {cond}"


files = {os.path.basename(f)[len("trials_"):-4]: f
         for f in glob.glob(os.path.join(OUT, "trials_*.csv"))}
conds = [c for c in ORDER if c in files]
static_ref = None
per_rows, sum_rows = [], []
for cond in conds:
    df = pd.read_csv(files[cond])
    subs = sorted(df.subject.unique())
    if len(subs) != 16:
        print(f"skip {cond}: only {len(subs)} participants (run incomplete)")
        continue
    check_static(df, cond)
    per_rows.extend(per_participant(df, cond))

per = pd.DataFrame(per_rows)
per["pnum"] = per.paper_id.str[1:].astype(int)
per = per.sort_values(["condition", "pnum"], key=lambda c: c.map(
    {k: i for i, k in enumerate(ORDER)}) if c.name == "condition" else c)
per = per.drop(columns="pnum")


def summarise(p, cond, pol):
    """One summary row: pooled accuracy with bootstrap CI, gain over static, sign test."""
    rng = np.random.default_rng(42)
    n_tot = p.n_strokes.sum()
    acc = p[f"{pol}_n_correct"].sum() / n_tot * 100
    lo, hi = boot_ci(p, f"{pol}_n_correct", "n_strokes", rng) * 100
    st_acc = p.static_n_correct.sum() / n_tot * 100
    out = dict(condition=cond if pol != "static" else "static (no update)",
               description=DESC.get(cond, "") if pol != "static"
               else "frozen cross-participant LOSO model",
               policy=pol, n_participants=len(p), n_strokes=int(n_tot),
               labels_per_participant_mean=p.labels_used.mean() if pol != "static" else 0,
               labels_per_participant_min=int(p.labels_used.min()) if pol != "static" else 0,
               labels_per_participant_max=int(p.labels_used.max()) if pol != "static" else 0,
               labels_total=int(p.labels_used.sum()) if pol != "static" else 0,
               label_fraction=p.labels_used.sum() / n_tot if pol != "static" else 0,
               acc_pooled=acc, acc_pooled_ci_lo=lo, acc_pooled_ci_hi=hi,
               acc_participant_mean=p[f"{pol}_acc"].mean(),
               acc_participant_sd=p[f"{pol}_acc"].std(ddof=1),
               fq_acc_participant_mean=p[f"{pol}_fq_acc"].mean(),
               fq_acc_pooled=p[f"{pol}_fq_n_correct"].sum() / p[f"{pol}_fq_n"].sum() * 100)
    if pol != "static":
        g = p[f"{pol}_acc"] - p.static_acc
        wins, losses, ties = int((g > 0).sum()), int((g < 0).sum()), int((g == 0).sum())
        rng2 = np.random.default_rng(42)
        idx = rng2.integers(0, len(p), (N_BOOT, len(p)))
        gb = ((p[f"{pol}_n_correct"].values - p.static_n_correct.values)[idx].sum(1)
              / p.n_strokes.values[idx].sum(1) * 100)
        fqg = p[f"{pol}_fq_acc"] - p.static_fq_acc
        # Exact two-sided sign test on participants; ties are dropped.
        out.update(
            gain_pooled_pp=acc - st_acc,
            gain_pooled_ci_lo=np.percentile(gb, 2.5),
            gain_pooled_ci_hi=np.percentile(gb, 97.5),
            gain_participant_mean_pp=g.mean(),
            gain_participant_min_pp=g.min(),
            gain_participant_max_pp=g.max(),
            fq_gain_participant_mean_pp=fqg.mean(),
            n_beat_static=wins, n_below_static=losses, n_tied_static=ties,
            sign_test_p_two_sided=stats.binomtest(wins, wins + losses, 0.5).pvalue
            if wins + losses else np.nan,
            n_beat_static_final_quarter=int((fqg > 0).sum()),
            acc_pooled_vs_full_pp=np.nan)
        if pol == "online" and cond == "implicit90":
            u = p.labels_used.sum()
            prec = (p.pseudo_label_precision * p.labels_used).sum() / u if u else np.nan
            out["pseudo_label_precision_pooled"] = prec
            out["pseudo_label_precision_participant_mean"] = p.pseudo_label_precision.mean()
    return out


for cond in [c for c in ORDER if c in set(per.condition)]:
    p = per[per.condition == cond]
    if not sum_rows:
        sum_rows.append(summarise(p, cond, "static"))
    sum_rows.append(summarise(p, cond, "online"))
summ = pd.DataFrame(sum_rows)
if "full" in set(summ.condition):
    full_acc = float(summ.loc[summ.condition == "full", "acc_pooled"].iloc[0])
    summ["acc_pooled_vs_full_pp"] = np.where(summ.policy == "online",
                                             summ.acc_pooled - full_acc, np.nan)
summ.to_csv(os.path.join(OUT, "sparse_feedback_summary.csv"), index=False)
per.to_csv(os.path.join(OUT, "sparse_feedback_per_participant.csv"), index=False)

show = ["condition", "labels_per_participant_mean", "label_fraction", "acc_pooled",
        "acc_pooled_ci_lo", "acc_pooled_ci_hi", "acc_participant_mean",
        "fq_acc_participant_mean", "gain_pooled_pp", "n_beat_static",
        "sign_test_p_two_sided"]
pd.set_option("display.width", 250)
print(summ[[c for c in show if c in summ]].round(4).to_string(index=False))
if "pseudo_label_precision_pooled" in summ:
    print(summ[["condition", "pseudo_label_precision_pooled",
                "pseudo_label_precision_participant_mean"]].dropna().to_string(index=False))

# Alternative label schedules (--mask-rep 1 and 2), each summarized like the
# main run; together with mask_rep 0 they give the ranges in Table A1.
import re  # noqa: E402
sens_rows = []
for key, f in sorted(files.items()):
    mm = re.fullmatch(r"(k\d+|p\d+)_rep(\d+)", key)
    if not mm or mm.group(1) not in set(per.condition):
        continue
    df = pd.read_csv(f)
    if df.subject.nunique() != 16:
        print(f"skip {key}: run incomplete")
        continue
    check_static(df, key)
    cond, rep = mm.group(1), int(mm.group(2))
    sens_rows.append(summarise(pd.DataFrame(per_participant(df, cond, rep)), cond, "online")
                     | dict(mask_rep=rep))
for cond in sorted({r["condition"] for r in sens_rows}):
    sens_rows.append(summarise(per[per.condition == cond], cond, "online") | dict(mask_rep=0))
if sens_rows:
    sens = pd.DataFrame(sens_rows).sort_values(["condition", "mask_rep"])
    cols = ["condition", "mask_rep", "labels_per_participant_mean", "acc_pooled",
            "acc_pooled_ci_lo", "acc_pooled_ci_hi", "acc_participant_mean",
            "fq_acc_participant_mean", "gain_pooled_pp", "gain_pooled_ci_lo",
            "gain_pooled_ci_hi", "n_beat_static", "n_below_static", "n_tied_static",
            "sign_test_p_two_sided", "n_beat_static_final_quarter"]
    sens[cols].to_csv(os.path.join(OUT, "sparse_feedback_sensitivity_schedule.csv"),
                      index=False)
    print("\nSensitivity (which strokes are labelled; torch seed unchanged):")
    print(sens[cols].round(4).to_string(index=False))
