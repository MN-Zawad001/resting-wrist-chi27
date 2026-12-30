"""Neural family: an InceptionTime-style 1D CNN on the 10 x 128 stroke tensor.

Normalization statistics come from the fold's training tensors only; augmentation is
applied to training batches only, and test-time augmentation perturbs test inputs without
labels or updates. Fine-tuning starts from a leave-one-participant-out base model that
never saw the target participant (Appendix A, Neural family; Figure 3b; Table 2).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULTS = dict(epochs=150, lr=2e-3, wd=1e-4, batch=64, warmup=10,
                label_smooth=0.1, tta_k=3, nf=32, depth=6,
                ft_epochs=40, ft_lr=3e-4)


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def pick_device(name="auto"):
    """Apple GPU (mps) when available, else CPU, unless a device is named."""
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


class InceptionModule1d(nn.Module):
    """1 x 1 bottleneck, three convolutions (widths 9, 19, 39) and a max-pool branch."""

    def __init__(self, in_ch, nf=32, ks=(9, 19, 39), groupnorm=False):
        super().__init__()
        self.bottleneck = (nn.Conv1d(in_ch, nf, 1, bias=False)
                           if in_ch > nf else nn.Identity())
        mid = nf if in_ch > nf else in_ch
        self.convs = nn.ModuleList(
            [nn.Conv1d(mid, nf, k, padding=k // 2, bias=False) for k in ks])
        self.pool_conv = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1),
                                       nn.Conv1d(in_ch, nf, 1, bias=False))
        out_ch = nf * (len(ks) + 1)
        self.norm = (nn.GroupNorm(8, out_ch) if groupnorm
                     else nn.BatchNorm1d(out_ch))

    def forward(self, x):
        b = self.bottleneck(x)
        out = torch.cat([c(b) for c in self.convs] + [self.pool_conv(x)], dim=1)
        return F.relu(self.norm(out))


class InceptionTime1d(nn.Module):
    """Stack of inception modules with a residual connection every third module."""

    def __init__(self, n_ch=10, n_classes=8, nf=32, depth=6, groupnorm=False):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.shortcuts = nn.ModuleList()
        ch = n_ch
        out_ch = nf * 4
        for d in range(depth):
            self.blocks.append(InceptionModule1d(ch, nf, groupnorm=groupnorm))
            if d % 3 == 2:
                self.shortcuts.append(nn.Sequential(
                    nn.Conv1d(n_ch if d == 2 else out_ch, out_ch, 1, bias=False),
                    nn.GroupNorm(8, out_ch) if groupnorm else nn.BatchNorm1d(out_ch)))
            ch = out_ch
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                  nn.Dropout(0.4), nn.Linear(out_ch, n_classes))

    def forward(self, x):
        res, s = x, 0
        for d, blk in enumerate(self.blocks):
            x = blk(x)
            if d % 3 == 2:
                x = F.relu(x + self.shortcuts[s](res))
                res, s = x, s + 1
        return self.head(x)


def param_count(model):
    return sum(p.numel() for p in model.parameters())


def _rot_matrix(angle_std_deg, device):
    """Rotation about a random axis by a normally distributed angle (Rodrigues formula)."""
    axis = torch.randn(3, device=device)
    axis = axis / (axis.norm() + 1e-8)
    theta = torch.randn(1, device=device) * math.radians(angle_std_deg)
    K = torch.zeros(3, 3, device=device)
    K[0, 1], K[0, 2] = -axis[2], axis[1]
    K[1, 0], K[1, 2] = axis[2], -axis[0]
    K[2, 0], K[2, 1] = -axis[1], axis[0]
    return (torch.eye(3, device=device) + torch.sin(theta) * K
            + (1 - torch.cos(theta)) * (K @ K))


def rotate_raw(xb, angle_std_deg=5.0):
    """Apply one small random 3D rotation to the acc, gyro and integrated gyro triplets."""
    # the same rotation works for the integrated channels because it commutes with integration
    R = _rot_matrix(angle_std_deg, xb.device)
    out = xb.clone()
    for a, b in ((0, 3), (3, 6), (6, 9)):
        out[:, a:b] = torch.einsum("ij,bjt->bit", R, xb[:, a:b])
    return out


def time_scale(xb, lo=0.85, hi=1.15):
    """Uniform speed change: resample x(t * s) with clamping at the edges."""
    T = xb.shape[2]
    s = float(torch.empty(1).uniform_(lo, hi))
    grid = torch.arange(T, device=xb.device, dtype=xb.dtype) * s
    grid = grid.clamp(0, T - 1)
    i0 = grid.floor().long()
    i1 = (i0 + 1).clamp(max=T - 1)
    w = (grid - i0.to(xb.dtype)).view(1, 1, -1)
    return xb[:, :, i0] * (1 - w) + xb[:, :, i1] * w


def augment_norm(xb, jitter=0.03, scale=0.1, shift=8, ch_drop=0.1):
    """Augmentation after normalization: jitter, channel scaling, speed, shift, channel dropout."""
    xb = xb + jitter * torch.randn_like(xb)
    xb = xb * (1.0 + scale * torch.randn(xb.shape[0], xb.shape[1], 1,
                                         device=xb.device))
    xb = time_scale(xb)
    k = int(torch.randint(-shift, shift + 1, (1,)).item())
    xb = torch.roll(xb, shifts=k, dims=2)
    if ch_drop > 0:
        mask = (torch.rand(xb.shape[0], xb.shape[1], 1, device=xb.device)
                > ch_drop).to(xb.dtype)
        xb = xb * mask
    return xb


def _norm_stats(Xtr):
    mean = Xtr.mean(axis=(0, 2), keepdims=True)
    std = Xtr.std(axis=(0, 2), keepdims=True) + 1e-8
    return mean.astype(np.float32), std.astype(np.float32)


def train_neural(X_raw_tr, y_tr, seed, device, cfg=None, base_state=None,
                 fine_tune=False, norm_stats=None, groupnorm=False):
    """Train from scratch, or fine-tune from base_state (short low-rate schedule)."""
    cfg = dict(DEFAULTS, **(cfg or {}))
    set_seed(seed)
    n_classes = int(y_tr.max()) + 1 if len(y_tr) else 8
    n_classes = max(n_classes, 8)
    if norm_stats is None:
        mean, std = _norm_stats(X_raw_tr)
    else:
        mean, std = norm_stats
    model = InceptionTime1d(n_ch=X_raw_tr.shape[1], n_classes=n_classes,
                            nf=cfg["nf"], depth=cfg["depth"], groupnorm=groupnorm)
    if base_state is not None:
        model.load_state_dict(base_state)
    model.to(device)
    epochs = cfg["ft_epochs"] if fine_tune else cfg["epochs"]
    lr = cfg["ft_lr"] if fine_tune else cfg["lr"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["wd"])
    warm = 0 if fine_tune else cfg["warmup"]

    def lr_lambda(e):
        if e < warm:
            return (e + 1) / max(1, warm)
        p = (e - warm) / max(1, epochs - warm)
        return 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    lossf = nn.CrossEntropyLoss(label_smoothing=cfg["label_smooth"])
    Xraw = torch.from_numpy(X_raw_tr).to(device)
    mu = torch.from_numpy(mean).to(device)
    sd = torch.from_numpy(std).to(device)
    yt = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
    w = (1.0 / np.maximum(counts[y_tr], 1.0)).astype(np.float32)
    wt = torch.from_numpy(w).to(device)
    n, B = len(yt), cfg["batch"]
    model.train()
    for _ in range(epochs):
        # class-balanced sampling with replacement
        order = torch.multinomial(wt, n, replacement=True)
        for b in range(0, n, B):
            idx = order[b:b + B]
            if len(idx) < 2:
                continue
            # rotation in raw sensor space, before normalization
            xb = rotate_raw(Xraw[idx])
            xb = (xb - mu) / sd
            xb = augment_norm(xb)
            opt.zero_grad()
            loss = lossf(model(xb), yt[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()
    return model, mean, std


def predict_proba(model, mean, std, X_raw_te, device, tta_k=3, tta_seed=1234):
    """Mean softmax over one clean pass and tta_k slightly shifted and jittered passes."""
    Xn = (torch.from_numpy(X_raw_te).to(device)
          - torch.from_numpy(mean).to(device)) / torch.from_numpy(std).to(device)
    with torch.no_grad():
        probs = [torch.softmax(model(Xn), dim=1)]
        g = torch.Generator(device="cpu").manual_seed(tta_seed)
        for _ in range(tta_k):
            k = int(torch.randint(-3, 4, (1,), generator=g).item())
            xb = torch.roll(Xn, shifts=k, dims=2)
            xb = xb + 0.02 * torch.randn(xb.shape, generator=g).to(device)
            probs.append(torch.softmax(model(xb), dim=1))
    return torch.stack(probs).mean(0).cpu().numpy()


def state_to_cpu(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}
