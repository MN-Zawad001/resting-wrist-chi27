"""Shared training harness: data cache, folds, checkpoints, calibration and result tables.

Caches the 10 x 128 input tensor T and the feature table F, defines the within-participant,
enrollment and leave-one-participant-out folds (Appendix A, Input tensor and Folds), stores
every training unit, and aggregates predictions into results_a3_summary.csv (Tables 2, 3).
Writes cache/, checkpoints/, predictions/ and results/train_models/ under paths.OUT_DIR.
"""
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import engine as gaf  # noqa: F401  (used as ca.gaf by other modules)
import pipeline as igp
from paths import out_dir

from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

RANDOM_STATE = 42
N_T = 128                        # time steps per stroke after resampling
RAW_CHANNELS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
N_CH = 10                        # 6 raw, 3 integrated gyro, 1 log duration
INNER_VAL_FRAC = 0.15
SQ_RMS_THRESHOLD = 0.10          # rad/s, strong vs weak signal groups


def dirs():
    """Output folders for the cache, checkpoints, saved models and predictions."""
    return dict(cache=out_dir("cache"),
                ckpt=out_dir("checkpoints"),
                models=out_dir("checkpoints", "models"),
                pred=out_dir("predictions"))


def build_tensor(segments, meta):
    """(N, 10, 128) tensor: 6 raw channels, 3 integrated gyro angles, log(1 + duration)."""
    X = np.zeros((len(segments), N_CH, N_T), dtype=np.float32)
    for i, (seg, m) in enumerate(zip(segments, meta.itertuples())):
        s = igp.mirror_segment(seg, m.hand)
        t = s["timestamp_ms"].values.astype(float) / 1000.0
        dt = np.diff(t) if len(t) > 1 else np.array([0.01])
        dt = np.clip(dt, 0.0, 0.1)          # guards against watch clock resets
        for c, col in enumerate(RAW_CHANNELS):
            X[i, c] = igp._resample(s[col].values.astype(float), N_T)
        for c, col in enumerate(["gyro_x", "gyro_y", "gyro_z"]):
            w = s[col].values.astype(float)
            n = min(len(dt), len(w) - 1)
            cum = np.cumsum(0.5 * (w[:n] + w[1:n + 1]) * dt[:n]) if n > 0 else np.zeros(2)
            X[i, 6 + c] = igp._resample(cum, N_T)
        # resampling to 128 steps removes speed, so duration is kept as its own channel
        dur = max(1e-3, t[-1] - t[0]) if len(t) > 1 else 0.01
        X[i, 9] = np.log1p(dur)
    return X


def fingerprint(meta):
    """Short hash of the sorted stroke ids, stored with every cached result."""
    h = hashlib.sha256("|".join(sorted(meta["gesture_id"])).encode()).hexdigest()[:12]
    return f"n{len(meta)}_{h}"


def load_or_build_cache(force=False):
    """Tensor, feature table and stroke metadata; built from the raw data on the first call."""
    d = dirs()
    fp_path = os.path.join(d["cache"], "fingerprint.json")
    paths = dict(X=os.path.join(d["cache"], "tensors.npz"),
                 meta=os.path.join(d["cache"], "meta.pkl"),
                 fdf=os.path.join(d["cache"], "features_full.pkl"))
    if not force and all(os.path.exists(p) for p in list(paths.values()) + [fp_path]):
        meta = pd.read_pickle(paths["meta"])
        fdf = pd.read_pickle(paths["fdf"])
        X10 = np.load(paths["X"])["X10"]
        fp = json.load(open(fp_path))["fingerprint"]
        assert fp == fingerprint(meta), "cache fingerprint mismatch; rerun --stage cache --force"
        return X10, fdf, meta, fp
    print("Building cache from the raw data...", flush=True)
    segments, meta = igp.load_validated_segments(igp.DATA_DIR)
    X10 = build_tensor(segments, meta)
    fdf = igp.build_features(segments, meta, mirror=True, shape=True, physics=True)
    fp = fingerprint(meta)
    np.savez_compressed(paths["X"], X10=X10)
    meta.to_pickle(paths["meta"])
    fdf.to_pickle(paths["fdf"])
    json.dump(dict(fingerprint=fp, n_gestures=len(meta),
                   subjects=sorted(meta["subject"].unique()),
                   built=time.strftime("%Y-%m-%d %H:%M:%S")),
              open(fp_path, "w"), indent=1)
    # Signal-quality groups use no labels and are written once, before any model is trained.
    sq_path = os.path.join(d["cache"], "signal_quality_groups.csv")
    if not os.path.exists(sq_path):
        rows = []
        for subj in sorted(meta["subject"].unique()):
            idx = [i for i, m in enumerate(meta.itertuples()) if m.subject == subj]
            rms = [float(np.sqrt(np.mean(segments[i]["rotation_magnitude"].values ** 2)))
                   for i in idx]
            rows.append(dict(subject=subj, gyro_rms=round(float(np.mean(rms)), 4),
                             group="strong" if np.mean(rms) >= SQ_RMS_THRESHOLD else "weak",
                             criterion=f"mean per-gesture rotation_magnitude RMS >= {SQ_RMS_THRESHOLD}"))
        pd.DataFrame(rows).to_csv(sq_path, index=False)
        print(f"Signal-quality groups frozen -> {sq_path}")
        print(pd.DataFrame(rows)[["subject", "gyro_rms", "group"]].to_string(index=False))
    return X10, fdf, meta, fp


def make_folds(meta):
    """Within, enrollment and leave-one-participant-out folds as row indices."""
    folds = []
    idx_all = np.arange(len(meta))
    subjects = sorted(meta["subject"].unique())
    subj_vals = meta["subject"].values

    for subj in subjects:
        sub_idx = idx_all[subj_vals == subj]
        groups = meta.iloc[sub_idx]["gesture_id"].values
        k = min(5, len(np.unique(groups)))
        for j, (tr_l, te_l) in enumerate(
                GroupKFold(n_splits=k).split(sub_idx, groups=groups)):
            folds.append(dict(eval="within", fold_id=f"within|{subj}|{j}",
                              subject=subj, train=sub_idx[tr_l], test=sub_idx[te_l]))

    for subj in subjects:
        sub = meta[subj_vals == subj]
        sessions = sorted(sub["session"].unique())
        # enrollment: the first half of the participant's sessions in sorted session-id
        # order (not recording order)
        cal = set(sessions[:len(sessions) // 2])
        m = subj_vals == subj
        tr = idx_all[m & meta["session"].isin(cal).values]
        te = idx_all[m & ~meta["session"].isin(cal).values]
        if len(te) == 0 or meta.iloc[tr]["target"].nunique() < 2:
            continue
        folds.append(dict(eval="enroll", fold_id=f"enroll|{subj}",
                          subject=subj, train=tr, test=te))

    for subj in subjects:
        folds.append(dict(eval="loso", fold_id=f"loso|{subj}", subject=subj,
                          train=idx_all[subj_vals != subj],
                          test=idx_all[subj_vals == subj]))

    # core/val: an 85/15 split of each fold's training rows, grouped by stroke; val is used
    # only for the temperature and the validation-based weights, never for testing
    for f in folds:
        tr = f["train"]
        groups = meta.iloc[tr]["gesture_id"].values
        try:
            core_l, val_l = next(GroupShuffleSplit(
                n_splits=1, test_size=INNER_VAL_FRAC,
                random_state=RANDOM_STATE).split(tr, groups=groups))
            f["core"], f["val"] = tr[core_l], tr[val_l]
        except ValueError:
            f["core"], f["val"] = tr, np.array([], dtype=int)
        assert len(np.intersect1d(f["train"], f["test"])) == 0
        assert np.all(np.isin(f["val"], f["train"]))
    return folds


def folds_to_json(folds):
    return [{k: (v.tolist() if isinstance(v, np.ndarray) else v)
             for k, v in f.items()} for f in folds]


def fold_hash(folds):
    js = json.dumps(folds_to_json(folds), sort_keys=True)
    return hashlib.sha256(js.encode()).hexdigest()[:12]


def load_or_build_folds(meta):
    """Derive the folds and check them against cache/folds.json (written on the first call)."""
    d = dirs()
    path = os.path.join(d["cache"], "folds.json")
    folds = make_folds(meta)
    fh = fold_hash(folds)
    if os.path.exists(path):
        stored = json.load(open(path))
        assert stored["fold_hash"] == fh, \
            "FOLD DRIFT: cached folds.json no longer matches re-derived folds"
    else:
        json.dump(dict(fold_hash=fh, fingerprint=fingerprint(meta),
                       folds=folds_to_json(folds)), open(path, "w"))
    return folds, fh


def fit_temperature(proba_val, y_val):
    """Scalar T that minimizes the NLL of softmax(log p / T) on the inner validation rows."""
    if len(y_val) == 0 or proba_val is None or len(proba_val) == 0:
        return 1.0
    logp = np.log(np.clip(proba_val, 1e-7, 1.0))

    def nll(T):
        z = logp / max(T, 1e-3)
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        return -np.mean(np.log(np.clip(p[np.arange(len(y_val)), y_val], 1e-12, 1)))

    res = minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded")
    return float(res.x) if res.success else 1.0


def apply_temperature(proba, T):
    z = np.log(np.clip(proba, 1e-7, 1.0)) / max(T, 1e-3)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _slug(key):
    return key.replace(" ", "_").replace("|", "-").replace("/", "-")


class Runner:
    """Runs one training unit (model x fold x seed) and caches its output as an .npz file."""

    def __init__(self, fh, fp):
        self.d = dirs()
        self.fh, self.fp = fh, fp

    def path(self, key):
        return os.path.join(self.d["ckpt"], f"{_slug(key)}__{self.fh}.npz")

    def done(self, key):
        return os.path.exists(self.path(key))

    def run(self, key, fn, force=False):
        """Stored result for key, or fn() (a dict with test_idx, y_true, proba), saved."""
        p = self.path(key)
        if not force and os.path.exists(p):
            return dict(np.load(p, allow_pickle=False))
        t0 = time.time()
        out = fn()
        out = dict(out)
        out.setdefault("temperature", 1.0)
        out.setdefault("inner_val_acc", np.nan)
        out["runtime_s"] = time.time() - t0
        out["fold_hash"] = self.fh
        out["fingerprint"] = self.fp
        np.savez_compressed(p, **{k: np.asarray(v) for k, v in out.items()
                                  if not isinstance(v, (str,))},
                            **{k: v for k, v in out.items() if isinstance(v, str)})
        return out


def aggregate(records_key, units_by_fold, folds, meta, le, variant, model,
              eval_name, runner, extra=None):
    """Score one model under one protocol: add a summary row and save the pooled predictions."""
    per_subj_folds, rows = {}, []
    for f in folds:
        # names such as within_ft or within_vblend are scored on the within folds
        base_eval = eval_name.split("_")[0]
        if f["eval"] != base_eval or f["fold_id"] not in units_by_fold:
            continue
        u = units_by_fold[f["fold_id"]]
        proba = apply_temperature(np.asarray(u["proba"], float),
                                  float(u["temperature"]))
        y_true = np.asarray(u["y_true"], int)
        y_pred = proba.argmax(axis=1)
        acc = accuracy_score(y_true, y_pred)
        per_subj_folds.setdefault(f["subject"], []).append(acc)
        for i, ridx in enumerate(np.asarray(u["test_idx"], int)):
            rows.append(dict(row_idx=int(ridx), subject=f["subject"],
                             fold_id=f["fold_id"], y_true=int(y_true[i]),
                             y_pred=int(y_pred[i]),
                             conf=float(proba[i].max()),
                             proba=proba[i]))
    if not rows:
        return None
    # a participant's accuracy is the mean over their folds; the summary is across participants
    per_subj = {s: float(np.mean(a)) for s, a in sorted(per_subj_folds.items())}
    m, lo, hi = igp.mean_ci(list(per_subj.values()))
    y_true = np.array([r["y_true"] for r in rows])
    y_pred = np.array([r["y_pred"] for r in rows])
    pooled = accuracy_score(y_true, y_pred) * 100
    rec = dict(variant=variant, model=model, eval=eval_name,
               n_gestures=len(meta), n_classes=len(le.classes_),
               mean_acc=round(m * 100, 2), ci_lo=round(lo * 100, 2),
               ci_hi=round(hi * 100, 2), pooled_acc=round(pooled, 2),
               n_subjects=len(per_subj))
    for s, a in per_subj.items():
        rec[f"acc_{s}"] = round(a * 100, 2)
    rec.update(dict(fold_hash=runner.fh, data_fingerprint=runner.fp,
                    timestamp=time.strftime("%Y-%m-%d %H:%M")))
    if extra:
        rec.update(extra)
    records_key.append(rec)
    ridx = np.array([r["row_idx"] for r in rows])
    np.savez_compressed(
        os.path.join(runner.d["pred"], f"{_slug(variant + '__' + model + '__' + eval_name)}.npz"),
        y_true=y_true, y_pred=y_pred,
        subject=np.array([r["subject"] for r in rows]),
        onestroke=meta.iloc[ridx]["onestroke"].values,
        conf=np.array([r["conf"] for r in rows]),
        proba=np.stack([r["proba"] for r in rows]),
        row_idx=ridx,
        fold_id=np.array([r["fold_id"] for r in rows]),
        classes=np.array(list(le.classes_)))
    print(f"    {variant:16s} {model:18s} {eval_name:9s} "
          f"mean {m*100:5.1f}% [{lo*100:5.1f}-{hi*100:5.1f}]  pooled {pooled:5.1f}%  "
          + "  ".join(f"{s}:{a*100:.0f}%" for s, a in per_subj.items()), flush=True)
    return rec


def save_records(records):
    """Merge records into results_a3_summary.csv; a newer row replaces an older one."""
    path = os.path.join(out_dir("results", "train_models"), "results_a3_summary.csv")
    if os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.DataFrame(records)
        merged = pd.concat([old, new]).drop_duplicates(
            subset=["variant", "model", "eval"], keep="last")
        merged.to_csv(path, index=False)
    else:
        pd.DataFrame(records).to_csv(path, index=False)
    return path


def label_encoder(fdf):
    return LabelEncoder().fit(fdf["target"])
