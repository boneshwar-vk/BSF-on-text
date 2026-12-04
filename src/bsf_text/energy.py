"""Energy: squared distance of a generation's feature vector to the centroid of correct
generations, with the generation's own question left out of the centroid.

    c       = the centroid rows (sampled generations judged correct)
    mu_-q   = (sum_{c} F - sum_{c in q} F) / (n_c - n_{c,q})
    E_i     = ||F_i||^2 - 2 F_i . mu_-q(i) + ||mu_-q(i)||^2          (float64)

F is the feature matrix of one layer: block norms or coordinates of a featurizer, or the
residual itself for `raw`. Leaving out one generation only rescales the energy
(E_loo = (n/(n-1))^2 E_full); leaving out the whole question removes a real bias,
because a question's generations are highly correlated.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch


@torch.no_grad()
def feature_matrix(feat, X_layer, space: str | None = None, batch: int = 128):
    """[N, d] residuals -> [N, D] features: scipy CSR for a sparse featurizer, else ndarray.

    space: "unit_norm" (D = n_units) or "coords" (D = n_units * unit_size); default
    feat.default_space. X_layer may be a memory-mapped float16 array.
    """
    space = space or feat.default_space
    N = len(X_layer)
    parts = []
    for i in range(0, N, batch):
        x = torch.from_numpy(np.ascontiguousarray(X_layer[i:i + batch]).astype(np.float32))
        f = feat.features(feat.encode(x), space)
        if feat.sparse:
            nz = f.nonzero(as_tuple=False)
            parts.append(sp.csr_matrix(
                (f[nz[:, 0], nz[:, 1]].double().cpu().numpy(),
                 (nz[:, 0].cpu().numpy(), nz[:, 1].cpu().numpy())), shape=tuple(f.shape)))
        else:
            parts.append(f.double().cpu().numpy())
    return sp.vstack(parts, format="csr") if feat.sparse else np.concatenate(parts)


def loo_energies(F, correct, groups):
    """(E_loo [N], E_full [N]) float64. correct [N] bool = centroid rows; groups [N] =
    question id of every row. Works on a scipy sparse matrix or an ndarray."""
    sparse = sp.issparse(F)
    F = F.tocsr().astype(np.float64) if sparse else np.asarray(F, dtype=np.float64)
    correct = np.asarray(correct, dtype=bool)
    groups = np.asarray(groups)
    N, n_c = F.shape[0], int(correct.sum())
    if n_c == 0:
        raise RuntimeError("empty centroid: no correct generations")
    rsum = lambda idx: np.asarray(F[idx].sum(axis=0)).ravel()
    sq = np.asarray(F.multiply(F).sum(axis=1)).ravel() if sparse else (F * F).sum(1)
    S = rsum(np.flatnonzero(correct))
    mu = S / n_c
    E_full = sq - 2.0 * np.asarray(F @ mu).ravel() + mu @ mu
    E_loo = np.empty(N, dtype=np.float64)
    order = np.argsort(groups, kind="stable")
    cuts = np.flatnonzero(np.diff(groups[order])) + 1
    for rows in np.split(order, cuts):
        crows = rows[correct[rows]]
        n_left = n_c - len(crows)
        if n_left <= 0:
            raise RuntimeError("leaving out this question empties the centroid: too few "
                               "correct generations for leave-one-question-out")
        mu_q = (S - rsum(crows)) / n_left if len(crows) else mu
        E_loo[rows] = sq[rows] - 2.0 * np.asarray(F[rows] @ mu_q).ravel() + mu_q @ mu_q
    return E_loo, E_full


def compute_energies(load_feat, X, layers, correct, groups, space: str | None = None,
                     batch: int = 128, log=print):
    """Energies of one featurizer at several layers.

    load_feat(layer) -> Featurizer (freed here). X [N, n_layers_total, d], indexed by the
    layer id. Returns (E_loo [N, L], E_full [N, L], space used, mean L0 per layer).
    """
    N = X.shape[0]
    E_loo = np.zeros((N, len(layers)))
    E_full = np.zeros((N, len(layers)))
    l0, used = [], space
    for j, layer in enumerate(layers):
        feat = load_feat(layer)
        used = space or feat.default_space
        F = feature_matrix(feat, X[:, layer], used, batch)
        E_loo[:, j], E_full[:, j] = loo_energies(F, correct, groups)
        l0.append(float(F.getnnz() / N) if sp.issparse(F) else float(F.shape[1]))
        log(f"  L{layer}: {F.shape[1]:,} features ({used}), mean non-zeros {l0[-1]:.1f}")
        feat.free()
    return E_loo, E_full, used, l0
