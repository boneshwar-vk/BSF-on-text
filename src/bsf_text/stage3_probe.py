"""Stage III — L1 logistic-regression detector on the top-100 sparse features.

OOD is strictly zero-shot: the SAME probe and the SAME HaluEval-selected feature
set are applied to TriviaQA. Nothing is refit. The scaler is fit on train only.
"""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from .metrics import all_metrics


def _make(C, cfg):
    return LogisticRegression(
        penalty=cfg.probe.penalty, solver=cfg.probe.solver, C=C,
        max_iter=cfg.probe.max_iter, tol=cfg.probe.tol,
        class_weight=cfg.probe.class_weight, random_state=cfg.seed,
    )


def select_C(X, y, cfg):
    lo = float(cfg.probe.C_search.low)   # YAML may hand these back as str
    hi = float(cfg.probe.C_search.high)  # e.g. '1.0e4' without a signed exponent
    n = int(cfg.probe.C_search.n)
    grid = np.logspace(np.log10(lo), np.log10(hi), n)
    skf = StratifiedKFold(n_splits=cfg.probe.cv_folds, shuffle=True, random_state=cfg.seed)
    best, best_auc, curve = None, -1.0, []
    for C in grid:
        aucs = []
        for tr, va in skf.split(X, y):
            sc = StandardScaler().fit(X[tr])
            m = _make(C, cfg).fit(sc.transform(X[tr]), y[tr])
            aucs.append(roc_auc_score(y[va], m.decision_function(sc.transform(X[va]))))
        curve.append({"C": float(C), "cv_auc": float(np.mean(aucs))})
        if np.mean(aucs) > best_auc:
            best, best_auc = float(C), float(np.mean(aucs))
    return best, best_auc, curve


def fit_probe(X_tr, y_tr, cfg, C=None):
    if C is None:
        C, _, _ = select_C(X_tr, y_tr, cfg)
    scaler = StandardScaler().fit(X_tr)            # TRAIN ONLY — leakage guard
    model = _make(C, cfg).fit(scaler.transform(X_tr), y_tr)
    return {"model": model, "scaler": scaler, "C": C}


def evaluate(probe, X, y) -> dict:
    z = probe["model"].decision_function(probe["scaler"].transform(X))
    p = 1.0 / (1.0 + np.exp(-z))
    return all_metrics(y, p)


def sparsity_report(probe) -> dict:
    w = probe["model"].coef_[0]
    return {"n_nonzero": int((w != 0).sum()), "n_total": int(w.size),
            "C": probe["C"], "l1_norm": float(np.abs(w).sum())}
