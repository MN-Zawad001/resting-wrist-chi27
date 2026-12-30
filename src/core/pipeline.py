"""Analyzed stroke segments, left-wrist mirroring and the engineered feature vector.

Cuts one segment per screened stroke (from 50 ms before the analyzed leg to the end of
the watch record), mirrors the gyroscope for left-wrist wearers and computes the feature
vector F of Table 3 (Appendix A, Feature family). Also holds the scikit-learn models and
the within-participant evaluation used for the screening check in Section 4.4.
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier, VotingClassifier,
                              StackingClassifier)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

import engine as gaf
import paths

RANDOM_STATE = 42
DATA_DIR = paths.DATA_DIR
N_SHAPE = 16                         # points per axis for the waveform shape
N_TRAJ = 8                           # points for the integrated rotation path
AXES = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
MIRROR_AXES = ["gyro_x", "gyro_z"]   # negated for a left-wrist wearer


def load_validated_segments(data_dir):
    """Watch segment and labels of every stroke that passes screening; returns (segments, meta)."""
    pairs, _cal_by_subject, _methods = gaf.load_multi(data_dir)
    if not pairs:
        sys.exit("ERROR: no sensor/touch pairs found.")
    segments, meta_rows = [], []
    for m in pairs:
        subj = m["subject"]
        val = gaf.validate_session(m["cal"], m["sensor"], m["touch"], m, subj)
        sdf = m["sensor"]
        hand = str(sdf["watch_hand"].iloc[0]) if "watch_hand" in sdf.columns else "Right"
        sess = str(sdf["session_id"].iloc[0])[:8]
        for r in val[val["keep"]].itertuples():
            st = sdf[sdf["trial_index"] == r.trial]
            st = st[st["timestamp_ms"] >= r.split_ts - 50].reset_index(drop=True)
            if len(st) < 3:
                continue
            segments.append(st)
            meta_rows.append(dict(
                subject=subj, session=sess, trial=int(r.trial), hand=hand,
                guided=m["guided"], condition=r.condition,
                onestroke=(r.from_lbl == "Center"),
                target=r.direction8,
                gesture_id=f"{subj}|{sess}|{r.trial}"))
    meta = pd.DataFrame(meta_rows)
    print(f"Validated gestures: {len(meta)}  "
          f"({meta.groupby('subject').size().to_dict()})")
    print(f"Hands: {meta.groupby('subject')['hand'].first().to_dict()}")
    return segments, meta


def mirror_segment(seg, hand):
    """Negate gyro x and z for a left-wrist wearer (reflection across the sagittal plane)."""
    if str(hand).lower() != "left":
        return seg
    seg = seg.copy()
    for col in MIRROR_AXES:
        seg[col] = -seg[col].values
    return seg


def _resample(v, n):
    if len(v) < 2:
        return np.zeros(n)
    src = np.linspace(0.0, 1.0, len(v))
    dst = np.linspace(0.0, 1.0, n)
    return np.interp(dst, src, v)


def stats_features(seg):
    return gaf.extract_gesture_features(seg)


def shape_features(seg):
    """Waveform of each axis on normalized time and the integrated gyro y and z path."""
    feats = {}
    t = seg["timestamp_ms"].values.astype(float)
    dt = np.diff(t) / 1000.0 if len(t) > 1 else np.array([0.01])
    for col in AXES:
        s = seg[col].values.astype(float)
        # divided by its RMS: the amplitude is already in the statistics block
        rms = np.sqrt(np.mean(s ** 2)) or 1.0
        for i, v in enumerate(_resample(s / rms, N_SHAPE)):
            feats[f"{col}_shape{i:02d}"] = float(v)
    for col in ["gyro_y", "gyro_z"]:
        w = seg[col].values.astype(float)
        n = min(len(dt), len(w) - 1)
        cum = np.cumsum(w[:n] * dt[:n]) if n > 0 else np.zeros(2)
        for i, v in enumerate(_resample(cum, N_TRAJ)):
            feats[f"{col}_traj{i:02d}"] = float(v)
    return feats


def physics_features(seg):
    """Net rotation per half of the stroke, rotation direction in the y-z plane, peak timing."""
    feats = {}
    t = seg["timestamp_ms"].values.astype(float)
    dt = np.diff(t) / 1000.0 if len(t) > 1 else np.array([0.01])
    net = {}
    for col in ["gyro_x", "gyro_y", "gyro_z"]:
        w = seg[col].values.astype(float)
        n = min(len(dt), len(w) - 1)
        net[col] = float(np.sum(w[:n] * dt[:n])) if n > 0 else 0.0
        half = n // 2
        feats[f"{col}_net_h1"] = float(np.sum(w[:half] * dt[:half])) if half > 0 else 0.0
        feats[f"{col}_net_h2"] = float(np.sum(w[half:n] * dt[half:n])) if n > half else 0.0
    mag = np.sqrt(net["gyro_y"] ** 2 + net["gyro_z"] ** 2) or 1.0
    ang = np.arctan2(net["gyro_z"], net["gyro_y"])
    feats["joy_angle_sin"] = float(np.sin(ang))
    feats["joy_angle_cos"] = float(np.cos(ang))
    feats["joy_gy_unit"] = net["gyro_y"] / mag
    feats["joy_gz_unit"] = net["gyro_z"] / mag
    feats["joy_mag"] = float(mag)
    rm = seg["rotation_magnitude"].values.astype(float)
    feats["peak_speed_pos"] = float(np.argmax(rm) / max(1, len(rm) - 1))
    am = seg["accel_magnitude"].values.astype(float)
    feats["peak_accel_pos"] = float(np.argmax(am) / max(1, len(am) - 1))
    return feats


def build_features(segments, meta, mirror=True, shape=True, physics=True):
    """One feature row per stroke; the blocks can be switched off for the ablation."""
    rows = []
    for seg, m in zip(segments, meta.itertuples()):
        s = mirror_segment(seg, m.hand) if mirror else seg
        feat = stats_features(s)
        if shape:
            feat.update(shape_features(s))
        if physics:
            feat.update(physics_features(s))
        feat["is_onestroke"] = float(m.onestroke)
        rows.append(feat)
    fdf = pd.DataFrame(rows).replace([np.inf, -np.inf], 0).fillna(0)
    for c in ["target", "subject", "gesture_id", "session"]:
        fdf[c] = meta[c].values
    fdf["onestroke"] = meta["onestroke"].values
    return fdf


META_COLS = ["target", "subject", "gesture_id", "session", "onestroke"]


def xy(fdf):
    """Feature matrix (meta columns dropped) and the feature names."""
    cols = [c for c in fdf.columns if c not in META_COLS]
    X = np.nan_to_num(fdf[cols].values.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    return X, cols


def make_model(name):
    """Scaler plus classifier, by name."""
    if name == "Random Forest":
        clf = RandomForestClassifier(n_estimators=400, random_state=RANDOM_STATE,
                                     class_weight="balanced", n_jobs=-1)
    elif name == "Extra Trees":
        clf = ExtraTreesClassifier(n_estimators=600, random_state=RANDOM_STATE,
                                   class_weight="balanced", n_jobs=-1)
    elif name == "HistGB (tuned)":
        clf = HistGradientBoostingClassifier(learning_rate=0.08, max_iter=350,
                                             max_leaf_nodes=31, l2_regularization=1.0,
                                             random_state=RANDOM_STATE)
    elif name == "SVM (RBF)":
        clf = SVC(kernel="rbf", C=20, gamma="scale", class_weight="balanced",
                  probability=True, random_state=RANDOM_STATE)
    elif name == "Soft Voting":
        clf = VotingClassifier(
            estimators=[("et", ExtraTreesClassifier(n_estimators=600, random_state=RANDOM_STATE,
                                                    class_weight="balanced", n_jobs=-1)),
                        ("rf", RandomForestClassifier(n_estimators=400, random_state=RANDOM_STATE,
                                                      class_weight="balanced", n_jobs=-1)),
                        ("hgb", HistGradientBoostingClassifier(learning_rate=0.08, max_iter=350,
                                                               l2_regularization=1.0,
                                                               random_state=RANDOM_STATE)),
                        ("svm", SVC(kernel="rbf", C=20, gamma="scale", class_weight="balanced",
                                    probability=True, random_state=RANDOM_STATE))],
            voting="soft", n_jobs=-1)
    elif name == "Stacking (LR meta)":
        clf = StackingClassifier(
            estimators=[("et", ExtraTreesClassifier(n_estimators=400, random_state=RANDOM_STATE,
                                                    class_weight="balanced", n_jobs=-1)),
                        ("rf", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE,
                                                      class_weight="balanced", n_jobs=-1)),
                        ("hgb", HistGradientBoostingClassifier(learning_rate=0.08, max_iter=250,
                                                               l2_regularization=1.0,
                                                               random_state=RANDOM_STATE)),
                        ("svm", SVC(kernel="rbf", C=20, gamma="scale", class_weight="balanced",
                                    probability=True, random_state=RANDOM_STATE))],
            final_estimator=LogisticRegression(max_iter=2000, C=1.0),
            stack_method="predict_proba", cv=5, n_jobs=-1)
    else:
        raise ValueError(name)
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def eval_within(fdf, model_name, n_splits=5):
    """Within-participant accuracy: folds grouped by stroke, SMOTE inside each training split."""
    le = LabelEncoder().fit(fdf["target"])
    per_subj, y_true, y_pred, pred_subj, pred_one, conf = {}, [], [], [], [], []
    for subj, sub in fdf.groupby("subject"):
        X, _ = xy(sub)
        y = le.transform(sub["target"])
        groups = sub["gesture_id"].values
        k = min(n_splits, len(np.unique(groups)))
        fold_acc = []
        for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
            if len(np.unique(y[tr])) < 2:
                continue
            Xtr, ytr = gaf.smote_fit_train(X[tr], y[tr])
            m = make_model(model_name).fit(Xtr, ytr)
            p = m.predict(X[te])
            fold_acc.append(accuracy_score(y[te], p))
            y_true.extend(y[te]); y_pred.extend(p)
            pred_subj.extend([subj] * len(te))
            pred_one.extend(sub.iloc[te]["onestroke"].tolist())
            try:
                conf.append(m.predict_proba(X[te]).max(axis=1))
            except Exception:
                conf.append(np.full(len(te), np.nan))
        if fold_acc:
            per_subj[subj] = float(np.mean(fold_acc))
    return per_subj, dict(y_true=np.array(y_true), y_pred=np.array(y_pred),
                          subject=np.array(pred_subj), onestroke=np.array(pred_one),
                          conf=np.concatenate(conf) if conf else np.array([]),
                          classes=list(le.classes_))


def mean_ci(vals):
    """Mean with a t-based 95% interval across units, clipped to [0, 1]."""
    vals = np.asarray(list(vals), float)
    n = len(vals)
    if n == 0:
        return np.nan, np.nan, np.nan
    m = vals.mean()
    if n < 2 or vals.std(ddof=1) == 0:
        return m, m, m
    margin = stats.t.ppf(0.975, df=n - 1) * vals.std(ddof=1) / np.sqrt(n)
    return m, max(0.0, m - margin), min(1.0, m + margin)
