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
