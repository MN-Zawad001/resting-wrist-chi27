#!/usr/bin/env python3
"""Online personalization with sparse feedback (Section 5.4; Table A1; Table 3, row 11).

As online_personalization.py, but the model is updated only after a revealed label: every stroke
(full), every k-th (k2, k5, k10), a random share (p50, p20, p10) or confident own predictions
(implicit90). Run: python3 sparse_feedback.py --condition k5 [--mask-rep 1]; the trials_*.csv go
to results/sparse_feedback/. Table A1 uses all eight conditions, and --mask-rep 1, 2 for k5, p20, k10.
"""

import _setup  # noqa: F401
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import harness as ca
import models_neural as mn
import online_personalization as op2
import paths

FINE_TUNE_LR = op2.FINE_TUNE_LR
REPLAY_BATCH = op2.REPLAY_BATCH
STEPS_PER_TRIAL = op2.STEPS_PER_TRIAL
SEED = op2.SEED
IMPLICIT_THRESHOLD = 0.90

CONDITIONS = {
    "full": ("every", 1),
    "k2": ("every", 2),
    "k5": ("every", 5),
    "k10": ("every", 10),
    "p50": ("random", 0.50),
    "p20": ("random", 0.20),
    "p10": ("random", 0.10),
    "implicit90": ("implicit", IMPLICIT_THRESHOLD),
}


def reveal_mask(kind, param, n, subj_index, rep=0):
    """Boolean mask of the strokes whose label is revealed (None for implicit feedback)."""
    # rep > 0 changes only which strokes are labelled: the phase of the
    # every-k-th schedule or the seed of the random mask.
    if kind == "every":
        return (np.arange(n) + 1 + rep) % int(param) == 0
    if kind == "random":
        key = [SEED, subj_index, int(round(param * 100))] + ([rep] if rep else [])
        rng = np.random.default_rng(key)
        m = np.zeros(n, dtype=bool)
        m[rng.choice(n, size=int(round(param * n)), replace=False)] = True
        return m
    return None


def run_user(held, subj_index, meta, X10, y_all, base, device, kind, param,
             rep=0):
    """Replay one participant's strokes, updating only after revealed (or pseudo) labels."""
    sub_mask = meta["subject"].values == held
    sub = meta[sub_mask].copy()
    sub_idx = np.arange(len(meta))[sub_mask]
    order = np.lexsort((sub["gesture_id"].str.split("|").str[2].astype(int).values,
                        sub["session"].values))
    sub_idx = sub_idx[order]
    y = y_all[sub_idx]
    mu = torch.from_numpy(base["mean"]).to(device)
    sd = torch.from_numpy(base["std"]).to(device)
    Xt = (torch.from_numpy(X10[sub_idx]).to(device) - mu) / sd
    yt = torch.from_numpy(y.astype(np.int64)).to(device)
    n = len(y)
    reveal = reveal_mask(kind, param, n, subj_index, rep)

    def make(warm):
        m = mn.InceptionTime1d(ca.N_CH, 8, mn.DEFAULTS["nf"], mn.DEFAULTS["depth"])
        if warm:
            m.load_state_dict(base["state"])
        m.to(device)
        return m

    static = make(True)
    static.eval()
    online = make(True)
    scratch = make(False)
    opt = torch.optim.AdamW(online.parameters(), lr=FINE_TUNE_LR,
                            weight_decay=1e-4)
    opt_s = torch.optim.AdamW(scratch.parameters(), lr=FINE_TUNE_LR,
                              weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    g = torch.Generator().manual_seed(SEED)
    buf_idx, buf_lab = [], []
    n_labels = 0
    rows = []
    for t in range(n):
        # Prediction and TTA draws are the same as in online_personalization.py,
        # so the full condition reproduces its output exactly.
        online.eval()
        with torch.no_grad():
            ps = torch.softmax(static(Xt[t:t + 1]), 1)[0]
            po = torch.softmax(online(Xt[t:t + 1]), 1)[0]
            tta = [po]
            for _ in range(3):
                k = int(torch.randint(-3, 4, (1,), generator=g).item())
                xb = torch.roll(Xt[t:t + 1], shifts=k, dims=2)
                xb = xb + 0.02 * torch.randn(xb.shape, generator=g).to(device)
                tta.append(torch.softmax(online(xb), 1)[0])
            pt = torch.stack(tta).mean(0)
        with torch.no_grad():
            scratch.eval()
            psc = torch.softmax(scratch(Xt[t:t + 1]), 1)[0]
        y_true = int(yt[t])
        if kind == "implicit":
            conf_o = float(po.max())
            update = conf_o >= param
            lab = int(po.argmax())
        else:
            update = bool(reveal[t])
            lab = y_true
        for policy, p in (("static", ps), ("online", po), ("online_tta", pt),
                          ("scratch", psc)):
            rows.append(dict(subject=held, trial_seq=t, policy=policy,
                             correct=int(int(p.argmax()) == y_true),
                             conf=float(p.max()),
                             updated=int(update),
                             label_used=(lab if update else -1),
                             label_used_correct=(int(lab == y_true) if update else -1)))
        if not update:
            continue
        # The replay buffer holds only the labelled strokes so far.
        n_labels += 1
        buf_idx.append(t)
        buf_lab.append(lab)
        b_idx = torch.tensor(buf_idx, dtype=torch.int64).to(device)
        b_lab = torch.tensor(buf_lab, dtype=torch.int64).to(device)
        online.train(); scratch.train()
        seen = len(buf_idx)
        for _ in range(STEPS_PER_TRIAL):
            j = torch.randint(0, seen, (min(REPLAY_BATCH, seen),),
                              generator=g).to(device)
            xb = mn.augment_norm(Xt[b_idx[j]])
            tb = b_lab[j]
            for mdl, op in ((online, opt), (scratch, opt_s)):
                op.zero_grad()
                loss = lossf(mdl(xb), tb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                op.step()
    return rows, n_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=list(CONDITIONS))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--mask-rep", type=int, default=0,
                    help="sensitivity only: alternative label schedule (phase / mask seed)")
    args = ap.parse_args()
    kind, param = CONDITIONS[args.condition]
    device = mn.pick_device(args.device)
    mn.set_seed(SEED)
    X10, fdf, meta, fp = ca.load_or_build_cache()
    folds, fh = ca.load_or_build_folds(meta)
    le = ca.label_encoder(fdf)
    y_all = le.transform(fdf["target"])
    models_dir = paths.out_dir("checkpoints", "models")
    out_dir = paths.out_dir("results", "sparse_feedback")
    os.makedirs(out_dir, exist_ok=True)
    if args.mask_rep and kind == "implicit":
        sys.exit("--mask-rep does not apply to implicit90")
    suffix = f"_rep{args.mask_rep}" if args.mask_rep else ""
    out_csv = os.path.join(out_dir, f"trials_{args.condition}{suffix}.csv")
    print(f"condition={args.condition} mask_rep={args.mask_rep} kind={kind} "
          f"param={param} device={device} "
          f"torch={torch.__version__} fingerprint={fp} fold_hash={fh}", flush=True)
    all_rows = []
    t0 = time.time()
    subjects = sorted(meta["subject"].unique())
    for si, held in enumerate(subjects):
        p = os.path.join(models_dir, f"loso_{held}_s{SEED}.pt")
        if not os.path.exists(p):
            sys.exit(f"missing LOSO base {p}")
        b = torch.load(p, map_location="cpu", weights_only=False)
        base = dict(state=b["state"], mean=np.asarray(b["mean"]),
                    std=np.asarray(b["std"]))
        ts = time.time()
        rows, n_labels = run_user(held, si, meta, X10, y_all, base, device,
                                  kind, param, args.mask_rep)
        all_rows.extend(rows)
        df = pd.DataFrame(all_rows)
        df.insert(0, "condition", args.condition)
        df.insert(1, "mask_rep", args.mask_rep)
        df.to_csv(out_csv, index=False)
        d = df[df.subject == held]
        acc = d.groupby("policy").correct.mean() * 100
        print(f"  {held:12s} n={len(d)//4:3d} labels={n_labels:3d} "
              f"static={acc['static']:5.1f} online={acc['online']:5.1f} "
              f"scratch={acc['scratch']:5.1f}  ({time.time()-ts:5.1f}s)", flush=True)
    print(f"Saved -> {out_csv}  total {time.time()-t0:.0f}s", flush=True)
    print("RUN_DONE", flush=True)


if __name__ == "__main__":
    main()
