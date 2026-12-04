"""THE CONTROL THAT MATTERS MOST.

Plain logistic regression on dense resid_post from the same zone. If this lands
within ~1 AUC point of HalluSAE, the SAE machinery is not the source of the gain
and the paper's central claim is unsupported.

Motivation: Kantamneni et al., "Are Sparse Autoencoders Useful? A Case Study in
Sparse Probing" (ICML 2025, arXiv:2502.16681) find SAE probes underperform plain
logistic regression across data scarcity, imbalance, label noise and covariate
shift. A 100-d SAE probe beating a 21,504-d MLP is surprising against that.

Run this BEFORE you look at the HalluSAE numbers, so you cannot fool yourself.
"""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from ..metrics import all_metrics


def run_dense_control(X_tr, y_tr, X_te, y_te, X_ood, y_ood, seed=42, pool="concat"):
    """X_* are [N, n_layers, d_model] dense residuals for the zone layers."""
    def flat(X):
        return X.mean(1) if pool == "mean" else X.reshape(len(X), -1)

    Xtr, Xte, Xood = flat(X_tr), flat(X_te), flat(X_ood)
    grid = np.logspace(-4, 4, 20)
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    best, best_auc = None, -1.0
    for C in grid:
        aucs = []
        for tr, va in skf.split(Xtr, y_tr):
            sc = StandardScaler().fit(Xtr[tr])
            m = LogisticRegression(penalty="l2", C=C, max_iter=2000,
                                   class_weight="balanced", random_state=seed)
            m.fit(sc.transform(Xtr[tr]), y_tr[tr])
            aucs.append(roc_auc_score(y_tr[va], m.decision_function(sc.transform(Xtr[va]))))
        if np.mean(aucs) > best_auc:
            best, best_auc = float(C), float(np.mean(aucs))

    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(penalty="l2", C=best, max_iter=2000,
                           class_weight="balanced", random_state=seed)
    m.fit(sc.transform(Xtr), y_tr)
    sig = lambda z: 1 / (1 + np.exp(-z))
    return {
        "C": best, "cv_auc": best_auc, "pool": pool, "dim": int(Xtr.shape[1]),
        "id": all_metrics(y_te, sig(m.decision_function(sc.transform(Xte)))),
        "ood": all_metrics(y_ood, sig(m.decision_function(sc.transform(Xood)))),
    }
