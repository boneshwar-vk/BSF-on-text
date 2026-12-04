"""Statistics of the downstream comparison, as importable functions.

The point estimates follow the authors' earlier analysis code (same AUROC, the same
partial Spearman on rank residuals, the same question table and the same repeated
5-fold combination with KLE), so its numbers can be reproduced.

Bootstrap: B index vectors over QUESTIONS, drawn once and shared by every featurizer and
every metric. A per-generation metric uses all rows of the drawn questions (cluster
bootstrap). Intervals are the 2.5 and 97.5 percentiles.

Paired difference of featurizers a and b for a metric m:
    d_b    = m_a(idx_b) - m_b(idx_b)            on the SAME index vector
    diff   = m_a - m_b                          on the full sample
    ci     = percentiles of d_b
    p_boot = min(1, 2 * (min(#{d_b <= 0}, #{d_b >= 0}) + 1) / (B + 1))
"""
from __future__ import annotations

import numpy as np
from scipy import stats as _st

from . import kle_io

METRICS = ("auroc_energy", "spearman_kle", "spearman_kle_partial", "auroc_both", "gain",
           "s0_auroc", "s0_cohens_d")


def auroc(score, label) -> float:
    """Mann-Whitney U / (n_pos * n_neg); ties count one half. nan with < 2 of either class."""
    score, label = np.asarray(score, float), np.asarray(label, float)
    m = np.isfinite(score) & np.isfinite(label)
    pos, neg = score[m & (label == 1)], score[m & (label == 0)]
    if len(pos) < 2 or len(neg) < 2:
        return float("nan")
    r = _st.rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _resid(y, Z):
    if Z is None:
        return y - y.mean()
    Z = np.c_[np.ones(len(y)), Z]
    return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]


def spearman(x, y, controls=()):
    """(rho, p, n). Partial Spearman: ranks residualised on the ranks of the controls."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    controls = [np.asarray(c, float) for c in controls]
    m = np.all([np.isfinite(c) for c in (x, y, *controls)], axis=0)
    n, k = int(m.sum()), len(controls)
    if n < k + 5:
        return float("nan"), float("nan"), n
    rx, ry = _st.rankdata(x[m]), _st.rankdata(y[m])
    Z = np.column_stack([_st.rankdata(c[m]) for c in controls]) if k else None
    ex, ey = _resid(rx, Z), _resid(ry, Z)
    den = np.sqrt((ex ** 2).sum() * (ey ** 2).sum())
    if den == 0:
        return float("nan"), float("nan"), n
    r = float((ex * ey).sum() / den)
    df = n - 2 - k
    t = r * np.sqrt(df / max(1 - r * r, 1e-12))
    return r, float(2 * _st.t.sf(abs(t), df)), n


def cohens_d(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0)
    return float((a.mean() - b.mean()) / s) if s > 0 else 0.0


def question_table(recs, g_row, acc_threshold: float = 0.5) -> dict:
    """Per-question quantities, indexed by q_index (nan where the question is not used).

    A question is used (okq) if it is not a repeat of an earlier question text and has at
    least 2 sampled generations.
      gpe           mean of g_row over the question's sampled generations
      acc           share of its sampled generations that are right
      len           mean answer length in tokens (n_answer_tokens; nan if not recorded)
      greedy_wrong  1 if the most-likely answer is wrong, 0 if right, nan if there is none
      rows_by_q     {q: row indices of its sampled generations}, used questions only
    """
    g_row = np.asarray(g_row, float)
    acc = np.array([r["accuracy"] for r in recs], float)
    right = acc > acc_threshold
    is_ml = np.array([r["is_most_likely"] for r in recs], bool)
    qidx = np.array([r["q_index"] for r in recs], int)
    ntok = np.array([r.get("n_answer_tokens", np.nan) for r in recs], float)
    samp = ~is_ml
    n_q = int(qidx.max()) + 1
    dups = kle_io.duplicate_qindices(recs)
    Q = {k: np.full(n_q, np.nan) for k in ("gpe", "acc", "len", "greedy_wrong")}
    rows_by_q = {}
    order = np.argsort(qidx, kind="stable")
    for rows in np.split(order, np.flatnonzero(np.diff(qidx[order])) + 1):
        q = int(qidx[rows[0]])
        m = rows[samp[rows]]
        if q in dups or len(m) < 2:
            continue
        Q["gpe"][q] = g_row[m].mean()
        Q["acc"][q] = right[m].mean()
        Q["len"][q] = ntok[m].mean()
        ml = rows[is_ml[rows]]
        if len(ml):
            Q["greedy_wrong"][q] = float(not right[ml[0]])
        rows_by_q[q] = m
    return {**Q, "okq": np.isfinite(Q["gpe"]), "rows_by_q": rows_by_q, "right": right,
            "n_questions": n_q, "n_duplicates": len(dups)}


def cv_combo(xk, xg, y, repeats: int = 20, seed: int = 42) -> np.ndarray:
    """Out-of-fold P(wrong) of a logistic regression on standardised [xk, xg]: stratified
    5-fold, `repeats` repeats averaged, fixed seed."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.preprocessing import StandardScaler
    Z, y = np.c_[xk, xg], np.asarray(y).astype(int)
    pred, cnt = np.zeros(len(y)), np.zeros(len(y))
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed)
    for tr, te in cv.split(Z, y):
        sc = StandardScaler().fit(Z[tr])
        pred[te] += LogisticRegression(max_iter=2000).fit(
            sc.transform(Z[tr]), y[tr]).predict_proba(sc.transform(Z[te]))[:, 1]
        cnt[te] += 1
    return pred / cnt


# ------------------------------------------------------------------ bootstrap
def boot_indices(n: int, B: int, seed: int) -> np.ndarray:
    """[B, n] index vectors, each n draws with replacement from range(n)."""
    return np.random.default_rng(seed).integers(0, n, (B, n))


def boot_samples(fn, idx) -> np.ndarray:
    """fn(index array) -> float, for each row of idx."""
    return np.array([fn(b) for b in idx], dtype=float)


def ci95(samples) -> list:
    s = np.asarray(samples, float)
    if not np.isfinite(s).any():
        return [float("nan"), float("nan")]
    return [float(np.nanpercentile(s, 2.5)), float(np.nanpercentile(s, 97.5))]


def paired_diff(samples_a, samples_b, point_a: float, point_b: float) -> dict:
    """Difference a - b from bootstrap samples drawn on the same index vectors."""
    d = np.asarray(samples_a, float) - np.asarray(samples_b, float)
    d = d[np.isfinite(d)]
    B = len(d)
    p = min(1.0, 2.0 * (min(int((d <= 0).sum()), int((d >= 0).sum())) + 1) / (B + 1)) if B else float("nan")
    return {"diff": float(point_a - point_b), "ci": ci95(d), "p": p}


def holm(p) -> np.ndarray:
    """Holm-adjusted p-values over the finite entries; nan stays nan."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    o = ok[np.argsort(p[ok], kind="stable")]
    m = len(o)
    if m:
        out[o] = np.clip(np.maximum.accumulate([(m - i) * p[j] for i, j in enumerate(o)]), 0, 1)
    return out


def holm_floor(n_tests: int, B: int) -> float:
    """The smallest Holm-adjusted p a family of `n_tests` bootstrap p-values can reach.

    p_boot is never below 2 / (B + 1), and Holm multiplies the smallest p by the number
    of tests. If this floor is above the level you test at, NO row can be significant
    after adjustment, whatever the data: raise B (>= 2 * n_tests / level) or adjust over
    a smaller, pre-declared family.
    """
    return float(min(1.0, int(n_tests) * 2.0 / (int(B) + 1))) if n_tests else float("nan")


# ------------------------------------------------------------------ downstream
def downstream_metrics(g_row, recs, kle, idx=None, boot: int = 2000, cv_repeats: int = 20,
                       seed: int = 42, acc_threshold: float = 0.5) -> dict:
    """All metrics of one featurizer and one layer set.

    g_row [N]: energy score per generation (mean over the layer set). kle [n_q]: the KLE
    measure per question. idx [B, n_used]: shared bootstrap index vectors over the used
    questions (drawn here if None).

    Question level (one point per used question): label y = most-likely answer wrong.
      auroc_energy          AUROC(Q, y), Q = question mean of g over its sampled generations
      auroc_kle             AUROC(kle, y)
      auroc_both, gain      AUROC of the out-of-fold combination of kle and Q; minus auroc_kle
      spearman_kle          Spearman(kle, Q);  spearman_kle_partial: given length and accuracy
    Generation level (sampled generations of the used questions): wrong against right.
      s0_auroc, s0_cohens_d
    The combination is fitted once on the full sample and not refitted in the bootstrap.
    Returns {"point": {metric: value}, "samples": {metric: [B]}, "n_questions", "n_wrong", "idx"}.
    """
    g_row = np.asarray(g_row, float)
    kle = np.asarray(kle, float)
    qt = question_table(recs, g_row, acc_threshold)
    okq, Q, y, right = qt["okq"], qt["gpe"], qt["greedy_wrong"], qt["right"]
    if len(kle) != len(Q):
        raise ValueError(f"{len(kle)} KLE values for {len(Q)} questions")
    m4 = okq & np.isfinite(y) & np.isfinite(kle)
    Q4, k4 = np.where(m4, Q, np.nan), np.where(m4, kle, np.nan)
    pred = np.full(len(Q), np.nan)
    pred[m4] = cv_combo(kle[m4], Q[m4], y[m4], cv_repeats, seed)
    qs = np.flatnonzero(okq)
    rows_by_q = qt["rows_by_q"]
    # per-question pieces of the generation-level statistics
    wrong_g = {q: g_row[r][~right[r]] for q, r in rows_by_q.items()}
    right_g = {q: g_row[r][right[r]] for q, r in rows_by_q.items()}

    def metrics(sel) -> dict:
        a_k, a_b = auroc(k4[sel], y[sel]), auroc(pred[sel], y[sel])
        w = np.concatenate([wrong_g[q] for q in sel])
        c = np.concatenate([right_g[q] for q in sel])
        return {"auroc_energy": auroc(Q4[sel], y[sel]), "auroc_kle": a_k, "auroc_both": a_b,
                "gain": a_b - a_k,
                "spearman_kle": spearman(kle[sel], Q[sel])[0],
                "spearman_kle_partial": spearman(kle[sel], Q[sel], (qt["len"][sel], qt["acc"][sel]))[0],
                "s0_auroc": auroc(np.r_[w, c], np.r_[np.ones(len(w)), np.zeros(len(c))]),
                "s0_cohens_d": cohens_d(w, c)}

    point = metrics(qs)
    if idx is None:
        idx = boot_indices(len(qs), boot, seed)
    if idx.shape[1] != len(qs):
        raise ValueError("bootstrap index vectors do not match the number of used questions")
    rows = [metrics(qs[b]) for b in idx]
    samples = {k: np.array([r[k] for r in rows], float) for k in point}
    return {"point": point, "samples": samples, "n_questions": int(m4.sum()),
            "n_used_questions": int(len(qs)), "n_wrong": int(np.nansum(y[m4])), "idx": idx}


def summarise(res: dict) -> dict:
    """{metric: {value, ci}} from a downstream_metrics result."""
    return {k: {"value": float(v), "ci": ci95(res["samples"][k])} for k, v in res["point"].items()}
