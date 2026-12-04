"""Transfer probe with matched input counts.

Question: with the same number of probe inputs, which featurizer gives the better
hallucination probe, in distribution and on a second corpus without refitting?

Rules (the same for every featurizer):
  * candidates = all units of the chosen layers, pooled;
  * selection uses the in-distribution TRAIN split only;
  * kind `norm`:   n units give n inputs (||z_g|| of each unit);
    kind `coords`: n // S units give (n // S) * S inputs (all coordinates of each unit);
    raw: `coords` only (signed dimensions); non-negative scalar codes (Gemma Scope,
    relu_topk): `norm` only, because norm and coordinate are the same number;
  * selection score `effect`: |Cohen's d| between the classes on the train split, per
    input column; a unit's score for `coords` is the largest of its coordinates.
    Columns with fewer than `min_active` non-zero train rows score 0.
    `cdla`: mean |C_g| over train hallucination rows (needs Gemma's unembedding);
  * probe = the pipeline's L1 logistic regression (cfg.probe): C by 5-fold CV on
    train+val, scaler on train+val, in-distribution test, second corpus zero-shot.
    One fit per seed. The feature set and the data split are fixed, so a seed only
    changes the CV folds, i.e. which C is picked: the spread over seeds measures that
    choice and nothing else;
  * `raw_full`: reference row, L2 probe on all dimensions of the same layers (unmatched).
Headline numbers are those of the FIRST seed, with a bootstrap interval over rows (rows
are questions) from the same scores, so a point always lies in its interval. The mean and
sd over seeds are reported in separate columns (`*_seed_mean`, `*_seed_sd`). Paired
differences: rows of equal requested input count, first seed, same index vectors.
"""
from __future__ import annotations
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch

from .baselines.dense_probe import run_dense_control
from .stage2_cdla import cdla_block_scores, contrast_vector, pick_tokens
from .stage3_probe import evaluate, fit_probe, select_C, sparsity_report
from .stats import auroc, boot_indices, ci95, paired_diff

KINDS = ("norm", "coords")


def load_residuals(rows, actdir, layers, token_position: str = "last") -> np.ndarray:
    """[N, L, d] float32: each row's cached residual at the probe position.

    Cache format of the pipeline: <actdir>/<id>.npz with acts [n_layers, T, d].
    last = the last answer token, mean = the mean over answer tokens.
    """
    from pathlib import Path
    out = []
    for r in rows:
        acts = np.load(Path(actdir) / f"{r['id']}.npz")["acts"][layers].astype(np.float32)
        out.append(acts.mean(1) if token_position == "mean" else acts[:, -1])
    return np.stack(out)


def _csr(f: torch.Tensor):
    nz = f.nonzero(as_tuple=False)
    return sp.csr_matrix((f[nz[:, 0], nz[:, 1]].double().cpu().numpy(),
                          (nz[:, 0].cpu().numpy(), nz[:, 1].cpu().numpy())), shape=tuple(f.shape))


@torch.no_grad()
def pooled_features(feat, X_layer, batch: int = 256):
    """[N, d] residuals at one layer -> (norm, coords).

    norm: CSR [N, n_units] of ||z_g||, or None for a dense featurizer (raw).
    coords: CSR [N, n_units * unit_size] for a sparse featurizer, else ndarray.
    """
    norms, coords = [], []
    for i in range(0, len(X_layer), batch):
        z = feat.encode(torch.from_numpy(np.ascontiguousarray(X_layer[i:i + batch], dtype=np.float32)))
        if feat.sparse:
            norms.append(_csr(feat.features(z, "unit_norm")))
            coords.append(_csr(feat.features(z, "coords")))
        else:
            coords.append(feat.features(z, "coords").double().cpu().numpy())
    if feat.sparse:
        return sp.vstack(norms, format="csr"), sp.vstack(coords, format="csr")
    return None, np.concatenate(coords)


def effect_scores(F_train, y_train, min_active: int = 5) -> np.ndarray:
    """|Cohen's d| per column between y=1 and y=0. 0 for columns with fewer than
    `min_active` non-zero rows or no variance."""
    y = np.asarray(y_train).astype(bool)
    sparse = sp.issparse(F_train)
    F = F_train.tocsr().astype(np.float64) if sparse else np.asarray(F_train, np.float64)

    def moments(M):
        n = M.shape[0]
        s1 = np.asarray(M.sum(axis=0)).ravel()
        s2 = np.asarray(M.multiply(M).sum(axis=0)).ravel() if sparse else (M * M).sum(0)
        mean = s1 / max(n, 1)
        return mean, (s2 - n * mean ** 2) / max(n - 1, 1)

    (m1, v1), (m0, v0) = moments(F[y]), moments(F[~y])
    active = np.asarray((F != 0).sum(axis=0)).ravel()
    s = np.sqrt(np.clip((v1 + v0) / 2.0, 0, None))
    d = np.divide(np.abs(m1 - m0), s, out=np.zeros_like(s), where=s > 0)
    d[active < min_active] = 0.0
    return d


@torch.no_grad()
def cdla_unit_scores(feat, rows, actdir, layer: int, W_U: torch.Tensor,
                     token_rule: str = "divergence", gain: torch.Tensor | None = None) -> np.ndarray:
    """Mean |C_g| per unit over `rows` (pass the TRAIN hallucination rows), as Stage II:
    the code is read at the state that emitted the wrong token."""
    from pathlib import Path
    W = feat.W_units
    tot = torch.zeros(feat.n_units, dtype=torch.float64, device=W.device)
    for r in rows:
        z = np.load(Path(actdir) / f"{r['id']}.npz")
        j, t_w, t_c = pick_tokens(z["gen_ids"], z["gold_ids"], token_rule)
        code = feat.encode(torch.from_numpy(z["acts"][layer, j].astype(np.float32)))
        dv = contrast_vector(W_U, t_w, t_c, gain).to(W.device)
        tot += cdla_block_scores(code, W, dv).abs().double()
    return (tot / max(len(rows), 1)).cpu().numpy()


def pick_inputs(unit_scores, unit_size: int, kind: str, n_inputs: int):
    """(column indices, n_inputs_actual) for the best units.

    norm: the n best units, columns = unit ids. coords: the n // S best units, columns
    = all S coordinates of each (unit u has columns u*S .. u*S+S-1).
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    scores = np.asarray(unit_scores, float)
    S = int(unit_size)
    n_units = min(len(scores), n_inputs if kind == "norm" else n_inputs // S)
    units = np.argsort(-scores, kind="stable")[:n_units]
    cols = units if kind == "norm" else (units[:, None] * S + np.arange(S)).ravel()
    return cols.astype(np.int64), int(len(cols))


def allowed_kinds(feat) -> tuple:
    if not feat.sparse:
        return ("coords",)
    if feat.unit_size == 1 and not feat.signed:
        return ("norm",)
    return KINDS


def fit_eval(Xtr, ytr, Xte, yte, Xood, yood, cfg, seed: int) -> dict:
    """The pipeline's probe (stage3_probe) with `seed`; AUROCs as fractions plus the
    probabilities, for bootstrapping."""
    c = SimpleNamespace(probe=cfg.probe, seed=int(seed))
    C, cv_auc, _ = select_C(Xtr, ytr, c)
    probe = fit_probe(Xtr, ytr, c, C=C)
    score = lambda X: 1.0 / (1.0 + np.exp(-probe["model"].decision_function(probe["scaler"].transform(X))))
    s_id, s_ood = score(Xte), score(Xood)
    return {"C": float(C), "cv_auc": float(cv_auc), "id_auc": auroc(s_id, yte),
            "ood_auc": auroc(s_ood, yood), "n_nonzero": sparsity_report(probe)["n_nonzero"],
            "id": evaluate(probe, Xte, yte), "ood": evaluate(probe, Xood, yood),
            "scores_id": s_id, "scores_ood": s_ood}


def _dense(M, cols):
    M = M[:, cols]
    return np.asarray(M.todense()) if sp.issparse(M) else np.asarray(M)


def featurizer_inputs(load_feat, layers, X_id, X_ood, y, train, select: str = "effect",
                      cdla=None, min_active: int = 5) -> dict:
    """Pooled feature matrices of one featurizer over `layers`, and the selection scores.

    load_feat(layer) -> Featurizer (freed here). X_* [N, L, d] with L = len(layers).
    cdla: for select="cdla", a function (feat, layer) -> scores [n_units].
    """
    mats = {"id": {k: [] for k in KINDS}, "ood": {k: [] for k in KINDS}}
    scores = {k: [] for k in KINDS}
    info = {}
    for j, layer in enumerate(layers):
        feat = load_feat(layer)
        S = feat.unit_size
        info = {"unit_size": S, "kinds": allowed_kinds(feat), "kind": feat.kind,
                "describe": feat.describe, "n_units": feat.n_units * len(layers)}
        norm, coords = pooled_features(feat, X_id[:, j])
        norm_o, coords_o = pooled_features(feat, X_ood[:, j])
        unit = cdla(feat, layer) if select == "cdla" else None
        for kind, M, Mo in (("norm", norm, norm_o), ("coords", coords, coords_o)):
            if kind not in info["kinds"]:
                continue
            mats["id"][kind].append(M)
            mats["ood"][kind].append(Mo)
            if unit is not None:
                scores[kind].append(unit)
            elif kind == "norm":
                scores[kind].append(effect_scores(M[train], y[train], min_active))
            else:                                  # a unit is as good as its best coordinate
                scores[kind].append(effect_scores(M[train], y[train], min_active).reshape(-1, S).max(1))
        feat.free()
    stack = lambda Ms: sp.hstack(Ms, format="csr") if sp.issparse(Ms[0]) else np.concatenate(Ms, 1)
    for kind in info["kinds"]:
        mats["id"][kind], mats["ood"][kind] = stack(mats["id"][kind]), stack(mats["ood"][kind])
        scores[kind] = np.concatenate(scores[kind])
    return {**info, "mats": mats, "scores": scores}


def run_transfer(cfg, loaders: dict, layers, X_id, y, split, X_ood, y_ood, n_inputs=(100, 400),
                 kinds=KINDS, seeds=(0,), select: str = "effect", boot: int = 1000, cdla=None,
                 dense_reference: bool = True, log=print) -> dict:
    """loaders: {featurizer name: load_feat(layer)}. split: 'train' | 'val' | 'test' per
    in-distribution row. Returns {"rows", "summary", "paired", "selected", "raw_full"}."""
    y, y_ood, split = np.asarray(y).astype(int), np.asarray(y_ood).astype(int), np.asarray(split)
    train, trva, test = split == "train", (split == "train") | (split == "val"), split == "test"
    idx = {"id": boot_indices(int(test.sum()), boot, cfg.seed),
           "ood": boot_indices(len(y_ood), boot, cfg.seed + 1)}
    yy = {"id": y[test], "ood": y_ood}
    rows, summary, selected, first = [], [], {}, {}
    for name, load_feat in loaders.items():
        fi = featurizer_inputs(load_feat, layers, X_id, X_ood, y, train, select,
                               (lambda f, l: cdla(f, l)) if cdla else None)
        for kind in kinds:
            if kind not in fi["kinds"]:
                continue
            for n in n_inputs:
                cols, n_act = pick_inputs(fi["scores"][kind], fi["unit_size"], kind, n)
                selected[(name, kind, n)] = cols
                Xi, Xo = _dense(fi["mats"]["id"][kind], cols), _dense(fi["mats"]["ood"][kind], cols)
                per_seed = []
                for seed in seeds:
                    r = fit_eval(Xi[trva], y[trva], Xi[test], y[test], Xo, y_ood, cfg, seed)
                    if not per_seed:
                        first[(name, kind, n)] = {"id": r["scores_id"], "ood": r["scores_ood"]}
                    per_seed.append(r)
                    rows.append({"featurizer": name, "kind": kind, "n_inputs": n,
                                 "n_inputs_actual": n_act, "seed": seed, "C": r["C"],
                                 "cv_auc": r["cv_auc"], "id_auc": r["id_auc"], "ood_auc": r["ood_auc"],
                                 "n_nonzero": r["n_nonzero"]})
                s = {"featurizer": name, "kind": kind, "n_inputs": n, "n_inputs_actual": n_act}
                for sp_name in ("id", "ood"):
                    v = np.array([r[f"{sp_name}_auc"] for r in per_seed])
                    sc = first[(name, kind, n)][sp_name]
                    samp = np.array([auroc(sc[b], yy[sp_name][b]) for b in idx[sp_name]])
                    first[(name, kind, n)][sp_name + "_boot"] = samp
                    lo, hi = ci95(samp)
                    s.update({f"{sp_name}_auc": float(v[0]),          # first seed, as the interval
                              f"{sp_name}_ci_lo": lo, f"{sp_name}_ci_hi": hi,
                              f"{sp_name}_seed_mean": float(v.mean()),
                              f"{sp_name}_seed_sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0})
                s["first_seed"], s["n_seeds"] = int(seeds[0]), len(per_seed)
                summary.append(s)
                log(f"  {name:12s} {kind:6s} n={n_act:4d}  ID {s['id_auc']:.4f} "
                    f"[{s['id_ci_lo']:.4f}, {s['id_ci_hi']:.4f}]  OOD {s['ood_auc']:.4f} "
                    f"[{s['ood_ci_lo']:.4f}, {s['ood_ci_hi']:.4f}]  (seed {seeds[0]}; over "
                    f"{len(per_seed)} seeds: ID {s['id_seed_mean']:.4f} sd {s['id_seed_sd']:.4f})")
    paired = []
    keys = list(first)
    for i, ka in enumerate(keys):
        for kb in keys[i + 1:]:
            if ka[2] != kb[2]:
                continue
            for sp_name in ("id", "ood"):
                pa = auroc(first[ka][sp_name], yy[sp_name])
                pb = auroc(first[kb][sp_name], yy[sp_name])
                d = paired_diff(first[ka][sp_name + "_boot"], first[kb][sp_name + "_boot"], pa, pb)
                paired.append({"a": f"{ka[0]}:{ka[1]}", "b": f"{kb[0]}:{kb[1]}", "n_inputs": ka[2],
                               "split": sp_name, "diff": d["diff"], "ci_lo": d["ci"][0],
                               "ci_hi": d["ci"][1], "p_boot": d["p"]})
    ref = None
    if dense_reference:
        ref = run_dense_control(X_id[trva], y[trva], X_id[test], y[test], X_ood, y_ood, cfg.seed)
        ref["note"] = "L2 probe on all dimensions of the same layers; not input-matched"
        # the pipeline's metrics (`id`, `ood`) are in PERCENT; every other AUROC of this
        # module is a fraction, so the reference row gets the same two fields as the others
        ref["id_auc"], ref["ood_auc"] = ref["id"]["auc"] / 100.0, ref["ood"]["auc"] / 100.0
        ref["units"] = "id_auc, ood_auc: fractions, as in rows and summary; id, ood: percent"
        log(f"  raw_full ({ref['dim']} inputs)  ID {ref['id_auc']:.4f}  OOD {ref['ood_auc']:.4f}")
    return {"rows": rows, "summary": summary, "paired": paired, "selected": selected,
            "raw_full": ref}
