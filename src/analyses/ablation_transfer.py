#!/usr/bin/env python3
"""Sensor ablation and pairwise participant-to-participant transfer with Extra Trees features.

ablation: Section 3.2 para 2; Table 3 row 13 (gyroscope only 67.8%, accelerometer only 42.7%,
all channels 69.9%). transfer: Table 3 row 12 and Section 5.3 (14.2%, 36.2%, 12.3%, 30.6%;
mirrored vs unmirrored left-wrist channels). Reads the feature cache, the fold file and, for the
unmirrored matrix, the raw data folder; writes results/ablation_transfer/.
Run: python3 ablation_transfer.py [ablation|transfer]
"""

import _setup  # noqa: F401
import os
import sys

import numpy as np
import pandas as pd

import paths
import harness as ca

igp = ca.igp
gaf = ca.gaf
OUT = paths.out_dir("results", "ablation_transfer")


def fit_acc(fdf, tr_idx, te_idx, le, cols=None):
    """Extra Trees accuracy on te_idx after fitting on tr_idx (SMOTE on training rows only)."""
    X, allcols = igp.xy(fdf)
    if cols is not None:
        sel = [i for i, c in enumerate(allcols) if cols(c)]
        X = X[:, sel]
    ytr = le.transform(fdf.iloc[tr_idx]["target"])
    yte = le.transform(fdf.iloc[te_idx]["target"])
    Xtr, ytr = gaf.smote_fit_train(X[tr_idx], ytr)
    m = igp.make_model("Extra Trees").fit(Xtr, ytr)
    return float((m.predict(X[te_idx]) == yte).mean())


ACC_PREFIX = ("acc_x", "acc_y", "acc_z", "accel_magnitude", "jerk")
GYRO_PREFIX = ("gyro_x", "gyro_y", "gyro_z", "rotation_magnitude", "joy_")


def ablation(fdf, folds, le):
    """Within-participant accuracy with all, gyroscope-only and accelerometer-only feature columns."""
    def is_acc(c):
        return c.startswith(ACC_PREFIX)

    def is_gyro(c):
        return c.startswith(GYRO_PREFIX)

    subsets = {"all": None, "gyro-only": is_gyro, "acc-only": is_acc}
    rows = []
    for f in [f for f in folds if f["eval"] == "within"]:
        for name, sel in subsets.items():
            acc = fit_acc(fdf, f["train"], f["test"], le, cols=sel)
            rows.append(dict(subject=f["subject"], fold=f["fold_id"],
                             subset=name, acc=acc))
        print(f"  ablation {f['fold_id']} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "ablation.csv"), index=False)
    return df


def _transfer_matrix_csv(fdf, le, fname):
    """Train on all strokes of one participant, test on all strokes of another, for every ordered pair."""
    subjects = sorted(fdf["subject"].unique())
    idx_all = np.arange(len(fdf))
    rows = []
    for si in subjects:
        tr = idx_all[fdf["subject"].values == si]
        for sj in subjects:
            if sj == si:
                continue
            te = idx_all[fdf["subject"].values == sj]
            acc = fit_acc(fdf, tr, te, le)
            rows.append(dict(train=si, test=sj, acc=acc))
        print(f"  transfer ({fname}) from {si} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, fname), index=False)
    return df


def transfer(fdf, le, segments=None, meta=None):
    """Transfer matrix on the mirrored features and, given raw segments, on unmirrored features."""
    df = _transfer_matrix_csv(fdf, le, "transfer.csv")
    if segments is not None and meta is not None:
        print("  building UNMIRRORED feature table for the mirroring-benefit panel...",
              flush=True)
        fdf_u = igp.build_features(segments, meta, mirror=False, shape=True, physics=True)
        le_u = ca.label_encoder(fdf_u)
        _transfer_matrix_csv(fdf_u, le_u, "transfer_unmirrored.csv")
    return df


def main():
    X10, fdf, meta, fp = ca.load_or_build_cache()
    folds, fh = ca.load_or_build_folds(meta)
    le = ca.label_encoder(fdf)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "ablation"):
        ablation(fdf, folds, le)
    if which in ("all", "transfer"):
        segments, meta_seg = igp.load_validated_segments(igp.DATA_DIR)
        transfer(fdf, le, segments, meta_seg)
    print(f"curves -> {OUT}")


if __name__ == "__main__":
    main()
