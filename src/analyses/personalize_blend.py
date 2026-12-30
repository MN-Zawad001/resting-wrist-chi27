#!/usr/bin/env python3
"""Validation-weighted blend of the from-scratch and fine-tuned InceptionTime models.

Section 5.2; Section 5.4; Table 2; Table 3, rows 13 and 14; Appendix A, Validation weighting.
Reads the five-seed checkpoints of train_models.py (stages neural and personalize, run with
--seeds 42,43,44,45,46) and trains nothing. Run: python3 personalize_blend.py; it adds the
a3-incept+valblend rows to results/train_models/results_a3_summary.csv.
"""
import _setup  # noqa: F401
import argparse

import numpy as np

import harness as ca
import train_models as rx

SEEDS = [42, 43, 44, 45, 46]


def val_acc_by_fold(runner, cal_prefix, folds, eval_name):
    """Inner-validation (correct, total) per fold, read from the calibration checkpoints."""
    out = {}
    for f in folds:
        if f["eval"] != eval_name:
            continue
        u = rx.load_unit(runner, f"{cal_prefix}|{f['fold_id']}")
        if u is None:
            continue
        yv = np.asarray(u["y_true"], int)
        if len(yv) == 0:
            continue
        pv = np.asarray(u["proba"], float)
        out[f["fold_id"]] = (int((pv.argmax(1) == yv).sum()), len(yv))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", default="within,enroll")
    args = ap.parse_args()

    X10, fdf, meta, fp = ca.load_or_build_cache()
    folds, fh = ca.load_or_build_folds(meta)
    le = ca.label_encoder(fdf)
    y_all = le.transform(fdf["target"])
    runner = ca.Runner(fh, fp)

    records = []
    for eval_base in [e.strip() for e in args.evals.split(",")]:
        ub = rx.merge_seed_units(runner, "a3-incept", "a3-incept-cal",
                                 folds, eval_base, SEEDS, y_all)
        uf = rx.merge_seed_units(runner, "a3-incept-ft", "a3-incept-ft-cal",
                                 folds, eval_base, SEEDS, y_all)
        vb = val_acc_by_fold(runner, "a3-incept-cal", folds, eval_base)
        vf = val_acc_by_fold(runner, "a3-incept-ft-cal", folds, eval_base)

        efolds = [f for f in folds if f["eval"] == eval_base]
        blended = {}
        for f in efolds:
            fid = f["fold_id"]
            if fid not in ub or fid not in uf:
                continue
            # Validation counts are pooled over all of the participant's folds,
            # so each participant gets one pair of weights.
            sf = [g for g in efolds if g["subject"] == f["subject"]]
            cb = np.sum([vb.get(g["fold_id"], (0, 0)) for g in sf], axis=0)
            cf = np.sum([vf.get(g["fold_id"], (0, 0)) for g in sf], axis=0)
            ab = cb[0] / cb[1] if cb[1] else 0.0
            af = cf[0] / cf[1] if cf[1] else 0.0
            # Weight = inner-validation accuracy above chance (1/8).
            wb, wf = max(ab - 0.125, 1e-6), max(af - 0.125, 1e-6)
            wb, wf = wb / (wb + wf), wf / (wb + wf)
            b, ft = dict(ub[fid]), dict(uf[fid])
            b["proba"] = wb * np.asarray(b["proba"], float) + \
                         wf * np.asarray(ft["proba"], float)
            blended[fid] = b
        ca.aggregate(records, blended, folds, meta, le,
                     "a3-incept+valblend", "InceptionTime (val-weighted)",
                     eval_base + "_vblend", runner,
                     extra=dict(family="neural-valblend", n_seeds=len(SEEDS),
                                selection="per-wearer"))
    ca.save_records(records)
    print(f"\nsaved -> results_a3_summary.csv")


if __name__ == "__main__":
    main()
