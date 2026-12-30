"""Loading, pairing and first-stage screening of the watch and tablet recordings.

Reads one folder per participant (calibration file plus watch and tablet CSVs), pairs
the sessions, applies the stage-one criteria and the stage-two exclusion list written by
screen_strokes.py, and computes the whole-stroke statistics. Supports Section 4.4 and
Appendix A (Screening). Imported by the other modules; not run on its own.
"""
import glob
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.fft import fft
from imblearn.over_sampling import SMOTE

import paths

warnings.filterwarnings("ignore")

SENSOR_COLS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z",
               "accel_magnitude", "rotation_magnitude"]
THRESHOLDS = dict(angle=45, displacement=0.05, linearity=0.70,
                  min_sensor_samples=5, min_acc_mean=0.005, min_gyro_mean=0.005)
RANDOM_STATE = 42

EXCLUSIONS = set()


def _load_exclusions(data_dir):
    """Load the (session, trial) pairs removed by the second screening stage, if present."""
    global EXCLUSIONS
    path = paths.out_file("screening", "excluded_trials.csv")
    if os.path.isfile(path):
        ex = pd.read_csv(path)
        EXCLUSIONS = set(zip(ex["session"].astype(str), ex["trial"].astype(int)))
        print(f"applying {len(EXCLUSIONS)} outlier exclusions from {path}")
    return data_dir


def resolve_data_dir(data_arg):
    if data_arg and os.path.isdir(data_arg):
        return _load_exclusions(data_arg)
    for cand in [data_arg, paths.DATA_DIR]:
        if cand and os.path.isdir(cand):
            return _load_exclusions(cand)
    sys.exit(f"ERROR: data folder not found ({data_arg or paths.DATA_DIR}). "
             "Pass --data or set RW_DATA.")


def read_csv(path):
    return pd.read_csv(path, comment="#")


def load_calibration(data_dir):
    """Normalized (x, y) center of every dot, from the calibration file in data_dir."""
    cands = glob.glob(os.path.join(data_dir, "*Calibration*.csv"))
    if not cands:
        sys.exit("ERROR: no *Calibration*.csv found in the data folder.")
    cal = read_csv(cands[0])
    return {r["dot_label"]: (r["normalized_center_x"], r["normalized_center_y"])
            for _, r in cal.iterrows()}


def discover_pairs(folder, guided_flag):
    """Pair the watch (sensor) and tablet (touch) files of one folder."""
    if not os.path.isdir(folder):
        return []
    csvs = glob.glob(os.path.join(folder, "*.csv"))
    sensor = sorted(f for f in csvs if "_Touch" not in os.path.basename(f))
    touch = sorted(f for f in csvs if "_Touch" in os.path.basename(f))
    s_list = [(f, read_csv(f)) for f in sensor]
    t_list = [(f, read_csv(f)) for f in touch]
    # The two devices have independent clocks, so files are matched by their order in
    # time rather than by equal timestamps.
    s_list.sort(key=lambda x: x[1]["session_date"].iloc[0])
    t_list.sort(key=lambda x: x[1]["session_date"].iloc[0])

    if len(s_list) != len(t_list):
        n = min(len(s_list), len(t_list))
        print(f"  warning: {folder} has {len(s_list)} sensor and {len(t_list)} touch files; "
              f"pairing the first {n} by time order and leaving out the rest:")
        for sf, _ in s_list[n:]:
            print(f"        - unpaired sensor file: {os.path.basename(sf)}")
        for tf, _ in t_list[n:]:
            print(f"        - unpaired touch file: {os.path.basename(tf)}")

    pairs = []
    for (sf, sdf), (tf, tdf) in zip(s_list, t_list):
        pairs.append(dict(sensor_path=sf, sensor=sdf, touch=tdf, guided=guided_flag))
    return pairs


def assign_subject(meta, subject_regex):
    """Participant id of a session in a single-folder layout."""
    sdf = meta["sensor"]
    if "participant_id" in sdf.columns:
        return str(sdf["participant_id"].iloc[0]), "column:participant_id"
    if subject_regex:
        import re
        m = re.search(subject_regex, os.path.basename(meta["sensor_path"]))
        if m:
            return m.group(1) if m.groups() else m.group(0), "filename-regex"
    return str(sdf["session_id"].iloc[0])[:8], "fallback:session-as-subject"


def _is_guided_folder_name(name):
    """True for a preview (guided) folder, False for a no-preview folder, None if unclear."""
    n = name.lower()
    if "without" in n or re.search(r"(?:^|[\s_-])no(?:[\s_-]|$)", n):
        return False
    if "with" in n:
        return True
    if any(kw in n for kw in ("preview", "guidance", "guided")):
        return True
    return None


def _find_condition_leaf_dirs(root):
    """Every folder under root that directly holds data CSVs."""
    leaves = []
    for dirpath, _dirnames, filenames in os.walk(root):
        csvs = [f for f in filenames if f.lower().endswith(".csv") and "calibration" not in f.lower()]
        if csvs:
            leaves.append(dirpath)
    return sorted(leaves)


def discover_participant_candidates(root):
    """Subfolders of root that hold a calibration file, one per participant."""
    cands = []
    try:
        subdirs = sorted(d for d in os.listdir(root)
                         if os.path.isdir(os.path.join(root, d)) and not d.startswith("__MACOSX"))
    except FileNotFoundError:
        return []
    for d in subdirs:
        full = os.path.join(root, d)
        cal_files = sorted(glob.glob(os.path.join(full, "**", "*Calibration*.csv"), recursive=True))
        if cal_files:
            if len(cal_files) > 1:
                print(f"  warning: multiple calibration files under {full}; using {cal_files[0]}")
            cands.append((d, full, cal_files[0]))
        else:
            data_csvs = [f for f in glob.glob(os.path.join(full, "**", "*.csv"), recursive=True)
                         if "calibration" not in os.path.basename(f).lower()
                         and not os.path.basename(f).startswith(".")]
            if data_csvs:
                print(f"  warning: '{d}' has {len(data_csvs)} data CSV(s) but no *Calibration*.csv; "
                      f"this participant is skipped, because touches are scored against "
                      f"the participant's own calibration grid.")
    return cands


def _calibration_dict(cal_csv_path):
    cal = read_csv(cal_csv_path)
    return {r["dot_label"]: (r["normalized_center_x"], r["normalized_center_y"])
            for _, r in cal.iterrows()}


def load_multi(data_arg, subject_regex=None):
    """All sessions of all participants; returns (pairs, calibration by participant, id sources)."""
    root = resolve_data_dir(data_arg)
    cands = discover_participant_candidates(root)
    pairs, cal_by_subject, subj_methods = [], {}, set()

    if len(cands) >= 2:
        names = [c[0] for c in cands]
        print(f"MULTI-PARTICIPANT dataset detected: {names}")
        subj_methods.add("folder:participant-directory")
        for name, pdir, cal_path in cands:
            cal = _calibration_dict(cal_path)
            cal_by_subject[name] = cal
            n_before = len(pairs)
            for leaf in _find_condition_leaf_dirs(pdir):
                guided = _is_guided_folder_name(os.path.basename(leaf))
                if guided is None:
                    print(f"  warning: could not classify '{leaf}' as guided or unguided from "
                          f"its folder name; its sessions are left out of the preview comparison.")
                for m in discover_pairs(leaf, guided):
                    m["subject"] = name
                    m["cal"] = cal
                    pairs.append(m)
            print(f"  {name}: {len(pairs) - n_before} sessions, calibration={os.path.basename(cal_path)}")
    else:
        cal = load_calibration(root)
        ps = (discover_pairs(os.path.join(root, "DataWith Guidance"), True)
              + discover_pairs(os.path.join(root, "Data Without Guidance"), False))
        if not ps:
            ps = discover_pairs(root, None)
        for m in ps:
            subj, how = assign_subject(m, subject_regex)
            m["subject"] = subj
            m["cal"] = cal
            cal_by_subject[subj] = cal
            subj_methods.add(how)
            pairs.append(m)

    # Every sensor export on disk should have been loaded; list any that were not.
    all_sensor_csvs = [f for f in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)
                       if "connectgesture" in os.path.basename(f).lower()
                       and "calibration" not in os.path.basename(f).lower()
                       and "_touch" not in os.path.basename(f).lower()
                       and not os.path.basename(f).startswith(".")
                       and "__MACOSX" not in f]
    n_on_disk, n_loaded = len(all_sensor_csvs), len(pairs)
    if n_on_disk != n_loaded:
        loaded_paths = {os.path.abspath(m["sensor_path"]) for m in pairs}
        missing = [f for f in all_sensor_csvs if os.path.abspath(f) not in loaded_paths]
        print(f"  warning: {n_on_disk} sensor CSV(s) on disk but {n_loaded} session(s) loaded; "
              f"not loaded:")
        for f in missing:
            print(f"        - {f}")
    else:
        print(f"  data-integrity check: {n_loaded}/{n_on_disk} sensor sessions loaded (no drops).")
    return pairs, cal_by_subject, subj_methods


def expected_angle(cal, a, b):
    """Direction from dot a to dot b in degrees, y axis pointing up."""
    x0, y0 = cal[a]; x1, y1 = cal[b]
    return np.degrees(np.arctan2(-(y1 - y0), x1 - x0))


def direction8(angle_deg):
    """Eight-way sector label (E, NE, ..., SE) of a direction in degrees."""
    sectors = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    idx = int(((angle_deg % 360) + 22.5) // 45) % 8
    return sectors[idx]


def linearity_perpendicular(x, y):
    """1 minus the mean distance from the principal axis, relative to the chord length."""
    if len(x) < 3:
        return 0.0
    cx, cy = np.mean(x), np.mean(y)
    pts = np.stack([x - cx, y - cy], axis=1)
    _, _, Vt = np.linalg.svd(pts, full_matrices=False)
    line_dir = Vt[0]
    perp = np.array([-line_dir[1], line_dir[0]])
    mean_perp = np.mean(np.abs(pts @ perp))
    disp = np.sqrt((x[-1] - x[0]) ** 2 + (y[-1] - y[0]) ** 2)
    return 0.0 if disp < 1e-9 else float(max(0.0, 1.0 - mean_perp / disp))


def touch_direction_angle(x, y):
    """Start-to-end direction of a touch path in degrees, y axis pointing up."""
    return np.degrees(np.arctan2(-(y[-1] - y[0]), x[-1] - x[0]))


def angular_diff(a1, a2):
    return abs((a1 - a2 + 180) % 360 - 180)


def leg_split_index(cal, tt, from_label):
    """Touch sample where the analyzed leg starts: nearest to the source dot, 0 from Center."""
    if from_label == "Center":
        return 0
    fx, fy = cal[from_label]
    x = tt["normalized_x"].values
    y = tt["normalized_y"].values
    return int(np.argmin(np.sqrt((x - fx) ** 2 + (y - fy) ** 2)))


def validate_session(cal, sdf, tdf, meta, subject):
    """Stage-one screening of every trial in one session; one row per trial with a keep flag."""
    rows = []
    for tid in sdf["trial_index"].unique():
        st = sdf[sdf["trial_index"] == tid]
        tt = tdf[tdf["trial_index"] == tid].sort_values("timestamp_ms").reset_index(drop=True)
        from_lbl = st["from_dot_label"].iloc[0]
        to_lbl = st["to_dot_label"].iloc[0]
        cond = st["gesture_style"].iloc[0] if "gesture_style" in st.columns else "NA"
        if len(tt) < 3:
            continue
        si = leg_split_index(cal, tt, from_lbl)
        leg = tt.iloc[si:].reset_index(drop=True)
        split_ts = tt["timestamp_ms"].iloc[si]
        if len(leg) < 3:
            continue
        x, y = leg["normalized_x"].values, leg["normalized_y"].values
        exp = expected_angle(cal, from_lbl, to_lbl)
        t_ang = touch_direction_angle(x, y)
        disp = np.sqrt((x[-1] - x[0]) ** 2 + (y[-1] - y[0]) ** 2)
        lin = linearity_perpendicular(x, y)
        t_diff = angular_diff(t_ang, exp)
        t_max = leg["timestamp_ms"].max()
        # watch samples from 50 ms before the leg starts to 50 ms after it ends
        in_win = st[(st["timestamp_ms"] >= split_ts - 50) & (st["timestamp_ms"] <= t_max + 50)]
        seg = in_win if len(in_win) >= 3 else st
        keep = (t_diff <= THRESHOLDS["angle"] and disp >= THRESHOLDS["displacement"]
                and lin >= THRESHOLDS["linearity"] and len(in_win) >= THRESHOLDS["min_sensor_samples"]
                and seg["accel_magnitude"].mean() > THRESHOLDS["min_acc_mean"]
                and seg["rotation_magnitude"].mean() > THRESHOLDS["min_gyro_mean"])
        if (str(meta["sensor"]["session_id"].iloc[0])[:8], int(tid)) in EXCLUSIONS:
            keep = False
        rows.append(dict(subject=subject, session=str(meta["sensor"]["session_id"].iloc[0])[:8],
                         guided=meta["guided"], condition=cond, trial=tid,
                         from_lbl=from_lbl, to_lbl=to_lbl,
                         direction8=direction8(exp), split_ts=split_ts, keep=keep))
    return pd.DataFrame(rows)


def extract_gesture_features(grp):
    """Whole-stroke statistics, spectrum, jerk, net rotation and displacement proxy per axis."""
    feats = {}
    t = grp["timestamp_ms"].values
    dt = np.diff(t) / 1000.0 if len(t) > 1 else np.array([0.01])
    for col in SENSOR_COLS:
        s = grp[col].values.astype(float)
        feats[f"{col}_mean"] = np.mean(s)
        feats[f"{col}_std"] = np.std(s)
        feats[f"{col}_min"] = np.min(s)
        feats[f"{col}_max"] = np.max(s)
        feats[f"{col}_range"] = np.max(s) - np.min(s)
        feats[f"{col}_median"] = np.median(s)
        feats[f"{col}_iqr"] = np.percentile(s, 75) - np.percentile(s, 25)
        feats[f"{col}_skew"] = stats.skew(s)
        feats[f"{col}_kurt"] = stats.kurtosis(s)
        feats[f"{col}_rms"] = np.sqrt(np.mean(s ** 2))
        fv = np.abs(fft(s))[:len(s) // 2]
        feats[f"{col}_domfreq"] = int(np.argmax(fv[1:]) + 1) if len(fv) > 1 else 0
        feats[f"{col}_freq_energy"] = float(np.sum(fv ** 2))
    for col in ["acc_x", "acc_y", "acc_z"]:
        j = np.diff(grp[col].values.astype(float))
        feats[f"{col}_jerk_rms"] = np.sqrt(np.mean(j ** 2)) if len(j) else 0.0
        feats[f"{col}_jerk_max"] = np.max(np.abs(j)) if len(j) else 0.0
    for col in ["gyro_x", "gyro_y", "gyro_z"]:
        w = grp[col].values.astype(float)
        n = min(len(dt), len(w) - 1)
        feats[f"{col}_netrot"] = float(np.sum(w[:n] * dt[:n])) if n > 0 else 0.0
    # double integral of the de-meaned acceleration
    for col in ["acc_x", "acc_y"]:
        a = grp[col].values.astype(float) - grp[col].values.astype(float).mean()
        n = min(len(dt), len(a) - 1)
        feats[f"{col}_disp"] = float(np.sum(np.cumsum(a[:n] * dt[:n]) * dt[:n])) if n > 0 else 0.0
    feats["corr_acc_xy"] = np.corrcoef(grp["acc_x"], grp["acc_y"])[0, 1] if len(grp) > 2 else 0.0
    feats["corr_gyro_xy"] = np.corrcoef(grp["gyro_x"], grp["gyro_y"])[0, 1] if len(grp) > 2 else 0.0
    feats["duration_ms"] = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    feats["n_samples"] = len(grp)
    return feats


def smote_fit_train(X_tr, y_tr):
    """SMOTE on a training split; the split is returned unchanged when SMOTE cannot run."""
    counts = np.bincount(y_tr)
    counts = counts[counts > 0]
    if len(counts) < 2 or counts.min() < 2:
        return X_tr, y_tr
    k = int(max(1, min(4, counts.min() - 1)))
    try:
        return SMOTE(k_neighbors=k, random_state=RANDOM_STATE).fit_resample(X_tr, y_tr)
    except Exception:
        return X_tr, y_tr
