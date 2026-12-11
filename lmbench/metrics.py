"""Evaluation metrics on the fixed test set."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def evaluate(probs: np.ndarray, y: np.ndarray, test: np.ndarray, is_binary: bool) -> dict:
    yt, p = y[test], probs[test]
    pred = p.argmax(1)
    out = {
        "acc": float(np.mean(pred == yt)),
        "macro_f1": float(f1_score(yt, pred, average="macro", zero_division=0)),
        "roc_auc": float("nan"),
    }
    if is_binary and len(np.unique(yt)) == 2:
        out["roc_auc"] = float(roc_auc_score(yt, p[:, 1]))
    # primary metric follows the dataset's standard protocol
    out["primary"] = out["roc_auc"] if is_binary else out["acc"]
    out["primary_name"] = "roc_auc" if is_binary else "acc"
    return out


def guarantee_fields(probs: np.ndarray, y: np.ndarray, pool: np.ndarray, test: np.ndarray,
                     k: int, delta: float = 0.05) -> dict:
    """Pool error, test error and the transductive test-error bounds
    (uniform-split and stratified forms, plus balanced error) for one run."""
    from .guarantees import stratified_slacks, transductive_slack
    pred = probs.argmax(1)
    n, u = len(y), len(test)
    wrong = pred != y
    out = {"err_pool": float(wrong[pool].mean()), "err_test": float(wrong[test].mean())}
    out["err_test_bound"] = out["err_pool"] + transductive_slack(n, u, k, delta)
    classes = np.unique(y)
    n_c = [int(np.sum(y == c)) for c in classes]
    u_c = [int(np.sum(y[test] == c)) for c in classes]
    d_c = stratified_slacks(n_c, u_c, n, k, delta)
    eP = [float(wrong[pool][y[pool] == c].mean()) for c in classes]
    eT = [float(wrong[test][y[test] == c].mean()) if uc > 0 else 0.0 for c, uc in zip(classes, u_c)]
    out["err_test_bound_strat"] = float(sum(uc / u * (e + d) for uc, e, d in zip(u_c, eP, d_c)))
    out["ber_pool"] = float(np.mean(eP))
    out["ber_test"] = float(np.mean(eT))
    out["ber_test_bound"] = float(np.mean([e + d for e, d in zip(eP, d_c)]))
    return {a: round(b, 5) for a, b in out.items()}
