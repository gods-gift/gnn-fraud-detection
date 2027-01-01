"""Evaluation for the illicit (positive) class, the metric used in the Elliptic paper."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)


def best_threshold(y_true: np.ndarray, score: np.ndarray) -> float:
    """Threshold maximising illicit-F1. Call on the validation set only."""
    p, r, t = precision_recall_curve(y_true, score)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    # precision_recall_curve returns len(t) == len(p) - 1; last p/r pair has no threshold
    i = int(np.nanargmax(f1[:-1])) if len(t) else 0
    return float(t[i]) if len(t) else 0.5


def evaluate(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(score) >= threshold).astype(int)
    both = len(np.unique(y_true)) == 2
    return {
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "auprc": average_precision_score(y_true, score) if both else float("nan"),
        "roc_auc": roc_auc_score(y_true, score) if both else float("nan"),
        "threshold": float(threshold),
    }


def f1_by_timestep(y_true, score, time, threshold) -> dict[int, float]:
    pred = (np.asarray(score) >= threshold).astype(int)
    out = {}
    for t in np.unique(time):
        m = time == t
        out[int(t)] = f1_score(y_true[m], pred[m], zero_division=0)
    return out
