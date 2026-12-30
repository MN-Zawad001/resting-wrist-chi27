#!/usr/bin/env python3
"""Eight-way stroke classifiers: extra-trees and InceptionTime.

Section 5.2; Table 2; Table 3, rows 9, 13 and 14. Run after screen_strokes.py, one stage at a
time: python3 train_models.py --stage cache, then features, neural and personalize; the paper
used --seeds 42,43,44,45,46 for neural and personalize. Each fold x seed unit is checkpointed;
predictions/*.npz and results/train_models/results_a3_summary.csv are written under outputs/.
"""

import _setup  # noqa: F401
import argparse
import os
import time

import numpy as np

import harness as ca

FEAT_MODELS = ["Extra Trees", "Soft Voting"]
BASE_EVALS = ["within", "enroll", "loso"]


def unit_from_fold(fold, y_all, proba_te, T=1.0, val_acc=np.nan):
    """Checkpoint record for one fold: indices, labels, test probabilities, calibration."""
    return dict(test_idx=fold["test"], y_true=y_all[fold["test"]],
                proba=proba_te, temperature=T, inner_val_acc=val_acc,
                train_idx=fold["train"], val_idx=fold["val"])


def load_unit(runner, key):
    """Saved unit for key, or None if it has not been run."""
    p = runner.path(key)
    if not os.path.exists(p):
        return None
    return dict(np.load(p, allow_pickle=False))


def stage_features(ctx, force=False):
    """Feature-vector classifiers on every fold, with a temperature fitted on inner validation."""
    import models_features as mf
    X10, fdf, meta, folds, le, runner, y_all = ctx[:7]
    records = []
    for model_name in FEAT_MODELS:
        for eval_name in ctx_evals(ctx, BASE_EVALS):
            units = {}
            for f in [f for f in folds if f["eval"] == eval_name]:
                key = f"a3-features|{model_name}|{f['fold_id']}"

                def fn(f=f, model_name=model_name):
                    proba_te = mf.fit_predict_features(
                        fdf, f["train"], f["test"], model_name, le)
                    T, va = 1.0, np.nan
                    if len(f["val"]) > 0:
                        pv = mf.fit_predict_features(
                            fdf, f["core"], f["val"], model_name, le)
                        yv = y_all[f["val"]]
                        T = ca.fit_temperature(pv, yv)
                        va = float((pv.argmax(1) == yv).mean())
                    return unit_from_fold(f, y_all, proba_te, T, va)

                units[f["fold_id"]] = runner.run(key, fn, force=force)
            ca.aggregate(records, units, folds, meta, le, "a3-features",
                         model_name, eval_name, runner,
                         extra=dict(family="features"))
    ca.save_records(records)
    return records


def neural_cfg(runner, args):
    """Network training settings: the model defaults with an optional epoch override."""
    import models_neural as mn
    cfg = dict(mn.DEFAULTS)
    if args.epochs:
        cfg.update(epochs=args.epochs)
    return cfg


def _neural_cal_unit(runner, key, f, X10, y_all, seed, device, cfg, mn,
                     base=None, force=False):
    """Train on the fold's core split and score its inner-validation split."""
    def fn():
        if len(f["val"]) == 0:
            return dict(test_idx=f["val"], y_true=np.array([], int),
                        proba=np.zeros((0, 8)), temperature=1.0,
                        inner_val_acc=np.nan, train_idx=f["core"],
                        val_idx=f["val"])
        if base is None:
            model, mu, sd = mn.train_neural(X10[f["core"]], y_all[f["core"]],
                                            seed, device, cfg)
        else:
            model, mu, sd = mn.train_neural(
                X10[f["core"]], y_all[f["core"]], seed, device, cfg,
                base_state=base["state"], fine_tune=True,
                norm_stats=(base["mean"], base["std"]))
        pv = mn.predict_proba(model, mu, sd, X10[f["val"]], device,
                              tta_k=cfg["tta_k"])
        yv = y_all[f["val"]]
        return dict(test_idx=f["val"], y_true=yv, proba=pv,
                    temperature=ca.fit_temperature(pv, yv),
                    inner_val_acc=float((pv.argmax(1) == yv).mean()),
                    train_idx=f["core"], val_idx=f["val"])
    return runner.run(key, fn, force=force)


def merge_seed_units(runner, prefix, cal_prefix, folds, eval_base, seeds,
                     y_all):
    """Average the seeds' test probabilities per fold and attach that fold's temperature."""
    units = {}
    for f in [f for f in folds if f["eval"] == eval_base]:
        probas = []
        for s in seeds:
            u = load_unit(runner, f"{prefix}|s{s}|{f['fold_id']}")
            if u is None:
                probas = []
                break
            probas.append(np.asarray(u["proba"], float))
        if not probas:
            continue
        cal = load_unit(runner, f"{cal_prefix}|{f['fold_id']}")
        T = float(cal["temperature"]) if cal is not None else 1.0
        va = float(cal["inner_val_acc"]) if cal is not None else np.nan
        units[f["fold_id"]] = dict(test_idx=f["test"], y_true=y_all[f["test"]],
                                   proba=np.mean(probas, axis=0),
                                   temperature=T, inner_val_acc=va)
    return units


def stage_neural(ctx, args, force=False):
    """InceptionTime on every fold and seed."""
    import torch
    import models_neural as mn
    X10, fdf, meta, folds, le, runner, y_all = ctx[:7]
    device = mn.pick_device(args.device)
    cfg = neural_cfg(runner, args)
    seeds = args.seed_list
    sfx = (f"-e{cfg['epochs']}"
           if cfg["epochs"] != mn.DEFAULTS["epochs"] else "")
    base_name = f"a3-incept{sfx}"
    print(f"  neural: device={device}, epochs={cfg['epochs']}, seeds={seeds}, "
          f"variant={base_name}, "
          f"params={mn.param_count(mn.InceptionTime1d(ca.N_CH, len(le.classes_), cfg['nf'], cfg['depth'])):,}")
    records = []
    for eval_name in ctx_evals(ctx, BASE_EVALS):
        efolds = [f for f in folds if f["eval"] == eval_name]
        for f in efolds:
            for s in seeds:
                key = f"{base_name}|s{s}|{f['fold_id']}"

                def fn(f=f, s=s):
                    model, mu, sd = mn.train_neural(
                        X10[f["train"]], y_all[f["train"]], s, device, cfg)
                    # Leave-one-participant-out networks are kept: they are the
                    # population priors for fine-tuning and online personalization.
                    if f["eval"] == "loso":
                        torch.save(dict(state=mn.state_to_cpu(model), mean=mu,
                                        std=sd, seed=s, cfg=cfg),
                                   os.path.join(runner.d["models"],
                                                f"loso{sfx}_{f['subject']}_s{s}.pt"))
                    pte = mn.predict_proba(model, mu, sd, X10[f["test"]],
                                           device, tta_k=cfg["tta_k"])
                    return unit_from_fold(f, y_all, pte)

                runner.run(key, fn, force=force)
            _neural_cal_unit(runner, f"{base_name}-cal|{f['fold_id']}", f, X10,
                             y_all, seeds[0], device, cfg, mn, force=force)
        units = merge_seed_units(runner, base_name, f"{base_name}-cal",
                                 folds, eval_name, seeds, y_all)
        ca.aggregate(records, units, folds, meta, le, base_name,
                     "InceptionTime", eval_name, runner,
                     extra=dict(family="neural", n_seeds=len(seeds),
                                tta_k=cfg["tta_k"]))
    ca.save_records(records)
    return records


def _load_base(runner, subject, seed):
    """Saved leave-one-participant-out network for subject and seed, or None."""
    import torch
    p = os.path.join(runner.d["models"], f"loso_{subject}_s{seed}.pt")
    if not os.path.exists(p):
        return None
    b = torch.load(p, map_location="cpu", weights_only=False)
    return dict(state=b["state"], mean=np.asarray(b["mean"]),
                std=np.asarray(b["std"]))


def stage_personalize(ctx, args, force=False):
    """Fine-tune each participant's population prior on the fold's training split."""
    import models_neural as mn
    X10, fdf, meta, folds, le, runner, y_all = ctx[:7]
    device = mn.pick_device(args.device)
    cfg = neural_cfg(runner, args)
    if cfg["epochs"] != mn.DEFAULTS["epochs"]:
        print("  personalize: skipped, fine-tuning is defined on the "
              "default-epoch LOSO bases")
        return []
    seeds = args.seed_list
    records = []
    for eval_base in [e for e in ["within", "enroll"]
                      if e in ctx_evals(ctx, ["within", "enroll"])]:
        efolds = [f for f in folds if f["eval"] == eval_base]
        for f in efolds:
            for s in seeds:
                # The base was trained without this participant, so the only
                # data of theirs it sees is the fold's own training split.
                base = _load_base(runner, f["subject"], s)
                if base is None:
                    print(f"    missing LOSO base for {f['subject']} s{s}; "
                          f"run --stage neural --evals loso first")
                    return records
                key = f"a3-incept-ft|s{s}|{f['fold_id']}"

                def fn(f=f, s=s, base=base):
                    model, mu, sd = mn.train_neural(
                        X10[f["train"]], y_all[f["train"]], s, device, cfg,
                        base_state=base["state"], fine_tune=True,
                        norm_stats=(base["mean"], base["std"]))
                    pte = mn.predict_proba(model, mu, sd, X10[f["test"]],
                                           device, tta_k=cfg["tta_k"])
                    return unit_from_fold(f, y_all, pte)

                runner.run(key, fn, force=force)
            base0 = _load_base(runner, f["subject"], seeds[0])
            _neural_cal_unit(runner, f"a3-incept-ft-cal|{f['fold_id']}", f,
                             X10, y_all, seeds[0], device, cfg, mn,
                             base=base0, force=force)
        units = merge_seed_units(runner, "a3-incept-ft", "a3-incept-ft-cal",
                                 folds, eval_base, seeds, y_all)
        ca.aggregate(records, units, folds, meta, le, "a3-incept+ft",
                     "InceptionTime FT", eval_base + "_ft", runner,
                     extra=dict(family="neural-ft", n_seeds=len(seeds),
                                tta_k=cfg["tta_k"]))
    ca.save_records(records)
    return records


def ctx_evals(ctx, wanted):
    """The evaluations in wanted that were requested with --evals."""
    return [e for e in wanted if e in ctx[7]] if len(ctx) > 7 else wanted


def build_ctx(args):
    """Load (or build) the cache and folds and set up the checkpoint runner."""
    X10, fdf, meta, fp = ca.load_or_build_cache(force=(args.stage == "cache"
                                                       and args.force))
    folds, fh = ca.load_or_build_folds(meta)
    le = ca.label_encoder(fdf)
    runner = ca.Runner(fh, fp)
    y_all = le.transform(fdf["target"])
    print(f"ctx: {len(meta)} gestures, {meta['subject'].nunique()} subjects, "
          f"{len(folds)} folds, fold_hash={fh}, fingerprint={fp}")
    return [X10, fdf, meta, folds, le, runner, y_all, args.eval_list]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["cache", "features", "neural", "personalize"])
    ap.add_argument("--evals", default="within,enroll,loso")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    args.eval_list = args.evals.split(",")
    args.seed_list = [int(s) for s in args.seeds.split(",")]

    t0 = time.time()
    ctx = build_ctx(args)
    if args.stage == "cache":
        print("cache built.")
        return
    if args.stage == "features":
        stage_features(ctx, force=args.force)
    if args.stage == "neural":
        stage_neural(ctx, args, force=args.force)
    if args.stage == "personalize":
        stage_personalize(ctx, args, force=args.force)
    print(f"\nstage '{args.stage}' done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
