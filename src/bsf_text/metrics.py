from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score


def all_metrics(y_true, y_score, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = (y_score >= threshold).astype(int)
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    return {
        "auc": float(roc_auc_score(y_true, y_score) * 100),
        "acc": float(accuracy_score(y_true, y_pred) * 100),
        "recall": float(recall_score(y_true, y_pred, zero_division=0) * 100),
        "specificity": float(tn / (tn + fp) * 100) if (tn + fp) else 0.0,
        "n": int(len(y_true)),
    }
