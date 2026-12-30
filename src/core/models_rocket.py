"""Random-convolution family: MiniRocket transform with a ridge classifier.

The transform is fit on the training split of each fold only and then applied to the
test tensors. Probabilities are a softmax over the ridge decision function, calibrated
later by the harness. Used for commitment, prefix accuracy and identification
(Table 3, rows 15 to 17; Appendix A, Commitment).
"""
import numpy as np
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler

from sktime.transformations.panel.rocket import MiniRocketMultivariate

NUM_KERNELS = 10000


def _to_proba(decision, n_classes):
    """Softmax over the ridge decision values."""
    d = np.asarray(decision, float)
    if d.ndim == 1:
        d = np.stack([-d, d], axis=1)
    if d.shape[1] < n_classes:
        full = np.full((d.shape[0], n_classes), -1e6)
        return full
    z = d - d.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def make_transformer(num_kernels, seed, kind="mini"):
    if kind == "multi":
        try:
            from sktime.transformations.panel.rocket import MultiRocketMultivariate
            return MultiRocketMultivariate(num_kernels=num_kernels,
                                           random_state=seed)
        except Exception as e:
            print(f"    MultiRocket unavailable ({e}); falling back to "
                  f"MiniRocket {num_kernels}")
    return MiniRocketMultivariate(num_kernels=num_kernels, random_state=seed)


def fit_predict_rocket(X_tr, y_tr, X_te, n_classes, num_kernels=NUM_KERNELS,
                       seed=42, kind="mini"):
    """Fit transform, scaler and ridge on (X_tr, y_tr); return probabilities for X_te."""
    mr = make_transformer(num_kernels, seed, kind)
    dt = np.float64 if kind == "multi" else np.float32
    Ftr = np.asarray(mr.fit_transform(X_tr.astype(dt)))
    Fte = np.asarray(mr.transform(X_te.astype(dt)))
    sc = StandardScaler().fit(Ftr)
    clf = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10),
                            class_weight="balanced")
    clf.fit(sc.transform(Ftr), y_tr)
    dec = clf.decision_function(sc.transform(Fte))
    proba_local = _to_proba(dec, len(clf.classes_))
    if len(clf.classes_) == n_classes and np.all(clf.classes_ == np.arange(n_classes)):
        return proba_local
    # classes missing from the training split are mapped back to the global class ids
    full = np.full((len(X_te), n_classes), 1e-9)
    for j, c in enumerate(clf.classes_):
        full[:, int(c)] = proba_local[:, j]
    return full / full.sum(axis=1, keepdims=True)
