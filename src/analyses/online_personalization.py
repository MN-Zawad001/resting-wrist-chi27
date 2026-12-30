#!/usr/bin/env python3
"""Prequential online personalization of the cross-participant network.

Section 5.4; Figure 7; Table 3, row 10. Each stroke is scored by four policies (static, online,
online_tta, scratch) before its label is used. Reads the tensor cache and the seed-42 networks
saved by train_models.py --stage neural. Run: python3 online_personalization.py; it writes
results/online_personalization/online_personalization_v2s_results.csv.
"""

import _setup  # noqa: F401
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import harness as ca
import models_neural as mn
import paths

FINE_TUNE_LR = 5e-4
REPLAY_BATCH = 32
STEPS_PER_TRIAL = 2
SEED = 42


def run_user(held, meta, X10, y_all, base, device):
    """Replay one participant's strokes under the four policies; one row per stroke and policy."""
    sub_mask = meta["subject"].values == held
    sub = meta[sub_mask].copy()
    sub_idx = np.arange(len(meta))[sub_mask]
    # Replay order: sessions sorted by identifier (not by date), then trial index.
    order = np.lexsort((sub["gesture_id"].str.split("|").str[2].astype(int).values,
                        sub["session"].values))
    sub_idx = sub_idx[order]
    y = y_all[sub_idx]
    mu = torch.from_numpy(base["mean"]).to(device)
    sd = torch.from_numpy(base["std"]).to(device)
    Xt = (torch.from_numpy(X10[sub_idx]).to(device) - mu) / sd
    yt = torch.from_numpy(y.astype(np.int64)).to(device)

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
    rows = []
    for t in range(len(y)):
        # Stroke t is scored before its label is used.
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
        for policy, p in (("static", ps), ("online", po), ("online_tta", pt),
                          ("scratch", psc)):
            rows.append(dict(subject=held, trial_seq=t, policy=policy,
                             correct=int(int(p.argmax()) == int(yt[t])),
                             conf=float(p.max())))
        # Then the label is used: replay batches drawn from strokes 0..t.
        online.train(); scratch.train()
        seen = t + 1
        for _ in range(STEPS_PER_TRIAL):
            idx = torch.randint(0, seen, (min(REPLAY_BATCH, seen),),
                                generator=g).to(device)
            xb = mn.augment_norm(Xt[idx])
            for mdl, op in ((online, opt), (scratch, opt_s)):
                op.zero_grad()
                loss = lossf(mdl(xb), yt[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                op.step()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = mn.pick_device(args.device)
    # Seeded once for the whole run: the scratch initialization and the
    # augmentation draw from the global generator across participants.
    mn.set_seed(SEED)
    X10, fdf, meta, fp = ca.load_or_build_cache()
    folds, fh = ca.load_or_build_folds(meta)
    le = ca.label_encoder(fdf)
    y_all = le.transform(fdf["target"])
    models_dir = paths.out_dir("checkpoints", "models")
    out_csv = os.path.join(paths.out_dir("results", "online_personalization"),
                           "online_personalization_v2s_results.csv")
    all_rows = []
    for held in sorted(meta["subject"].unique()):
        p = os.path.join(models_dir, f"loso_{held}_s{SEED}.pt")
        if not os.path.exists(p):
            sys.exit(f"missing LOSO base {p}; run train_models.py --stage neural --evals loso")
        b = torch.load(p, map_location="cpu", weights_only=False)
        base = dict(state=b["state"], mean=np.asarray(b["mean"]),
                    std=np.asarray(b["std"]))
        rows = run_user(held, meta, X10, y_all, base, device)
        all_rows.extend(rows)
        df = pd.DataFrame(all_rows)
        df.to_csv(out_csv, index=False)
        dsub = df[df.subject == held]
        for policy in ["static", "online", "online_tta", "scratch"]:
            pp = dsub[dsub.policy == policy]
            n = len(pp)
            fq = pp.iloc[:n // 4]["correct"].mean() * 100
            lq = pp.iloc[-(n // 4):]["correct"].mean() * 100
            print(f"  {held:8s} {policy:10s} first-quarter {fq:5.1f}%  "
                  f"last-quarter {lq:5.1f}%", flush=True)
    df = pd.DataFrame(all_rows)
    print("\nPooled last-quarter accuracy by policy:")
    for policy in ["static", "online", "online_tta", "scratch"]:
        vals = []
        for s, dsub in df[df.policy == policy].groupby("subject"):
            n = len(dsub)
            vals.append(dsub.iloc[-(n // 4):]["correct"].mean())
        m, lo, hi = ca.igp.mean_ci(vals)
        print(f"  {policy:10s} mean {m*100:5.1f}% [{lo*100:.1f}-{hi*100:.1f}]")
    print(f"Saved -> {out_csv}")


if __name__ == "__main__":
    main()
