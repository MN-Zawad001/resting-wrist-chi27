"""Feature-based family: scikit-learn classifiers on the feature vector F, in the shared folds.

Trains the scikit-learn model on a fold's training rows (SMOTE inside the training split)
and returns class probabilities aligned with the other families, so that they can be
calibrated and compared row by row (Table 2, Features column; Appendix A, Feature family).
"""
import numpy as np

import harness as ca

igp = ca.igp
gaf = ca.gaf


def fit_predict_features(fdf, tr_idx, te_idx, model_name, le):
    """Fit on rows tr_idx and return probabilities for te_idx in le.classes_ order."""
    X, _ = igp.xy(fdf)
    ytr = le.transform(fdf.iloc[tr_idx]["target"])
    Xtr, ytr = gaf.smote_fit_train(X[tr_idx], ytr)
    m = igp.make_model(model_name).fit(Xtr, ytr)
    proba_local = m.predict_proba(X[te_idx])
    classes_local = m.named_steps["clf"].classes_
    n = len(le.classes_)
    if len(classes_local) == n and np.all(classes_local == np.arange(n)):
        return proba_local
    # a class absent from the training split gets a near-zero probability
    full = np.full((len(te_idx), n), 1e-9)
    for j, c in enumerate(classes_local):
        full[:, int(c)] = proba_local[:, j]
    return full / full.sum(axis=1, keepdims=True)
