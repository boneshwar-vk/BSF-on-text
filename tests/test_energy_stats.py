"""Energy with leave-one-question-out centroids, the statistics and the paired bootstrap (CPU)."""
import json
import pickle

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from bsf_text import kle_io
from bsf_text.bsf import BSFCodec, build_bsf
from bsf_text.energy import compute_energies, feature_matrix, loo_energies
from bsf_text.featurizers import BSFFeaturizer, RawFeaturizer
from bsf_text.stats import (METRICS, auroc, boot_indices, boot_samples, ci95, cohens_d, cv_combo,
                            downstream_metrics, holm, paired_diff, question_table, spearman, summarise)


def _brute(F, correct, groups):
    F = np.asarray(F.todense()) if sp.issparse(F) else np.asarray(F)
    F = F.astype(np.float64)
    loo, full = np.zeros(len(F)), np.zeros(len(F))
    mu = F[correct].mean(0)
    for i in range(len(F)):
        keep = correct & (groups != groups[i])                   # drop the question's correct rows
        loo[i] = ((F[i] - F[keep].mean(0)) ** 2).sum()
        full[i] = ((F[i] - mu) ** 2).sum()
    return loo, full


def _toy(n_q=30, per=5, D=40, density=0.2, seed=0):
    rng = np.random.default_rng(seed)
    F = rng.normal(size=(n_q * per, D)) * (rng.random((n_q * per, D)) < density)
    groups = np.repeat(np.arange(n_q), per)
    correct = rng.random(n_q * per) < 0.6
    return F, correct, groups


def test_loo_energies_equal_bruteforce():
    F, correct, groups = _toy()
    for M in (F, sp.csr_matrix(F)):
        loo, full = loo_energies(M, correct, groups)
        bl, bf = _brute(M, correct, groups)
        assert np.allclose(loo, bl, rtol=1e-10, atol=1e-10)
        assert np.allclose(full, bf, rtol=1e-10, atol=1e-10)
    perm = np.random.default_rng(1).permutation(len(F))          # rows in any order
    loo_p, _ = loo_energies(F[perm], correct[perm], groups[perm])
    assert np.allclose(loo_p, loo[perm])
    with pytest.raises(RuntimeError):
        loo_energies(F, np.zeros(len(F), bool), groups)
    only = groups == 3                                           # every correct row in one question
    with pytest.raises(RuntimeError):
        loo_energies(F, only, groups)


def test_loo_single_generation_is_rescaling():
    F, correct, _ = _toy(n_q=60, per=1)
    groups = np.arange(60)
    loo, full = loo_energies(F, correct, groups)
    n = correct.sum()
    assert np.allclose(loo[correct], (n / (n - 1)) ** 2 * full[correct])
    assert np.allclose(loo[~correct], full[~correct])            # not in the centroid: unchanged


def test_sparse_and_dense_paths_agree():
    F, correct, groups = _toy(seed=3)
    a, b = loo_energies(sp.csr_matrix(F), correct, groups), loo_energies(F, correct, groups)
    assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])
    assert a[0].dtype == np.float64 and (a[0] >= -1e-9).all()


def _feat(S=4, G=10, l0=3, d=16):
    torch.manual_seed(0)
    model, _ = build_bsf("vanilla", d, G, S, l0)
    return BSFFeaturizer(BSFCodec(model, torch.randn(d), 0.5, "vanilla", device="cpu"), "f")


def test_raw_energy_is_residual_distance():
    rng = np.random.default_rng(0)
    X = (rng.normal(size=(40, 3, 16)) * 5).astype(np.float16)    # [N, layers, d], as the cache
    groups = np.repeat(np.arange(8), 5)
    correct = rng.random(40) < 0.5
    raw = RawFeaturizer(16)
    F = feature_matrix(raw, X[:, 1], batch=7)
    assert isinstance(F, np.ndarray) and F.shape == (40, 16)
    assert np.array_equal(F, X[:, 1].astype(np.float64))
    loo, full = loo_energies(F, correct, groups)
    x = X[:, 1].astype(np.float64)
    assert np.allclose(full, ((x - x[correct].mean(0)) ** 2).sum(1))
    E_loo, E_full, space, l0 = compute_energies(lambda l: RawFeaturizer(16), X, [1, 2], correct,
                                                groups, log=lambda s: None)
    assert E_loo.shape == (40, 2) and np.allclose(E_loo[:, 0], loo) and space == "coords"
    # a sparse featurizer: CSR, both spaces, equal to the dense computation
    f = _feat()
    for sp_name, width in (("unit_norm", 10), ("coords", 40)):
        Fs = feature_matrix(f, X[:, 0], sp_name, batch=16)
        assert sp.issparse(Fs) and Fs.shape == (40, width)
        dense = f.features(f.encode(torch.from_numpy(X[:, 0].astype(np.float32))), sp_name).numpy()
        assert np.allclose(Fs.toarray(), dense, atol=1e-6)
        assert np.allclose(loo_energies(Fs, correct, groups)[0], loo_energies(dense, correct, groups)[0])
    assert (feature_matrix(f, X[:, 0]).getnnz(axis=1) == 3).all()   # default space: l0 blocks per row


def test_auroc_matches_sklearn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    y = (rng.random(300) < 0.3).astype(float)
    s = rng.normal(size=300) + y
    assert auroc(s, y) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    st = np.round(s)                                             # ties count one half
    assert auroc(st, y) == pytest.approx(roc_auc_score(y, st), abs=1e-12)
    s2, y2 = s.copy(), y.copy()
    s2[:10], y2[10:20] = np.nan, np.nan                          # nan rows are dropped
    ok = np.isfinite(s2) & np.isfinite(y2)
    assert auroc(s2, y2) == pytest.approx(roc_auc_score(y2[ok], s2[ok]), abs=1e-12)
    assert np.isnan(auroc(np.arange(5.0), np.array([1, 0, 0, 0, 0.0])))


def test_partial_spearman_matches_residual_pearson():
    from scipy import stats as st
    rng = np.random.default_rng(0)
    c = rng.normal(size=400)
    x, y = c + rng.normal(size=400), c + rng.normal(size=400)
    r, p, n = spearman(x, y)
    ref = st.spearmanr(x, y)
    assert r == pytest.approx(ref.statistic, abs=1e-12) and p == pytest.approx(ref.pvalue, rel=1e-6)
    assert n == 400
    rp, _, _ = spearman(x, y, (c,))
    rx, ry, rc = (st.rankdata(v) for v in (x, y, c))
    ex = rx - np.polyval(np.polyfit(rc, rx, 1), rc)
    ey = ry - np.polyval(np.polyfit(rc, ry, 1), rc)
    assert rp == pytest.approx(np.corrcoef(ex, ey)[0, 1], abs=1e-10)
    assert abs(rp) < 0.15 < r                                    # the shared cause is removed
    assert np.isnan(spearman(x[:4], y[:4])[0])


def _rec(row, q, gen, question, acc, ntok=3):
    return {"row": row, "qid": f"id{q}", "q_index": q, "gen_index": gen, "question": question,
            "response": "a", "accuracy": acc, "is_most_likely": gen == -1, "n_answer_tokens": ntok}


def test_question_table():
    recs = [
        _rec(0, 0, -1, "Who?", 1.0), _rec(1, 0, 0, "Who?", 1.0, 2), _rec(2, 0, 1, "Who?", 0.0, 4),
        _rec(3, 1, -1, "What?", 0.0), _rec(4, 1, 0, "What?", 0.0), _rec(5, 1, 1, "What?", 0.0),
        _rec(6, 1, 2, "What?", 1.0),
        _rec(7, 2, -1, " who? ", 1.0), _rec(8, 2, 0, "WHO?", 1.0), _rec(9, 2, 1, "who?", 1.0),
        _rec(10, 3, -1, "Where?", 1.0), _rec(11, 3, 0, "Where?", 1.0),      # one sample only
        _rec(12, 4, 0, "When?", 0.6), _rec(13, 4, 1, "When?", 0.4),         # no most-likely row
    ]
    g = np.arange(14, dtype=float) * 10
    t = question_table(recs, g)
    assert t["okq"].tolist() == [True, True, False, False, True]   # q2 repeats q0, q3 has 1 sample
    assert t["gpe"][0] == 15.0 and t["gpe"][1] == 50.0 and t["gpe"][4] == 125.0
    assert t["acc"][0] == 0.5 and t["acc"][1] == pytest.approx(1 / 3) and t["len"][0] == 3.0
    assert t["greedy_wrong"][0] == 0.0 and t["greedy_wrong"][1] == 1.0
    assert np.isnan(t["greedy_wrong"][4]) and np.isnan(t["gpe"][2])
    assert sorted(t["rows_by_q"]) == [0, 1, 4] and t["rows_by_q"][1].tolist() == [4, 5, 6]
    assert t["n_duplicates"] == 1
    assert kle_io.question_groups(recs)[7] == kle_io.question_groups(recs)[0]
    assert question_table(recs, g, acc_threshold=0.7)["acc"][4] == 0.0


def _corpus(n_q=120, per=6, seed=0, signal=1.5):
    """Records with a planted signal: wrong generations have higher energy."""
    rng = np.random.default_rng(seed)
    recs, g, row = [], [], 0
    hard = rng.random(n_q)                                       # P(wrong) per question
    for q in range(n_q):
        for gen in range(-1, per):
            wrong = rng.random() < hard[q]
            recs.append(_rec(row, q, gen, f"question {q}", 0.0 if wrong else 1.0,
                             ntok=int(rng.integers(1, 6))))
            g.append(signal * wrong + rng.normal())
            row += 1
    kle = hard + 0.3 * rng.normal(size=n_q)
    return recs, np.array(g), kle


def test_cv_combo_deterministic():
    recs, g, kle = _corpus()
    t = question_table(recs, g)
    y = t["greedy_wrong"].astype(int)
    a = cv_combo(kle, t["gpe"], y, repeats=3, seed=5)
    b = cv_combo(kle, t["gpe"], y, repeats=3, seed=5)
    assert np.array_equal(a, b) and ((a > 0) & (a < 1)).all()
    assert not np.array_equal(a, cv_combo(kle, t["gpe"], y, repeats=3, seed=6))
    assert auroc(a, y) > 0.6


def test_paired_bootstrap_self_is_exactly_zero():
    recs, g, kle = _corpus()
    a = downstream_metrics(g, recs, kle, boot=200, cv_repeats=2, seed=1)
    b = downstream_metrics(g.copy(), recs, kle, idx=a["idx"], cv_repeats=2, seed=1)
    assert set(METRICS) <= set(a["point"]) and a["n_questions"] == 120
    for m in ("auroc_energy", "spearman_kle", "spearman_kle_partial", "gain", "auroc_both",
              "s0_auroc", "s0_cohens_d"):
        d = paired_diff(a["samples"][m], b["samples"][m], a["point"][m], b["point"][m])
        assert d["diff"] == 0.0 and d["ci"] == [0.0, 0.0] and d["p"] == 1.0, m
        assert (a["samples"][m] - b["samples"][m] == 0.0).all(), m
    s = summarise(a)
    assert s["auroc_energy"]["ci"][0] <= s["auroc_energy"]["value"] <= s["auroc_energy"]["ci"][1]
    assert s["auroc_energy"]["value"] > 0.6 and s["s0_auroc"]["value"] > 0.7
    assert a["point"]["gain"] == pytest.approx(a["point"]["auroc_both"] - a["point"]["auroc_kle"])


def test_paired_bootstrap_detects_planted_gap():
    recs, g, kle = _corpus(n_q=200)
    noise = np.random.default_rng(9).normal(size=len(g))
    a = downstream_metrics(g, recs, kle, boot=300, cv_repeats=2, seed=1)
    b = downstream_metrics(noise, recs, kle, idx=a["idx"], cv_repeats=2, seed=1)
    for m in ("auroc_energy", "s0_auroc"):
        d = paired_diff(a["samples"][m], b["samples"][m], a["point"][m], b["point"][m])
        assert d["diff"] > 0.1 and d["ci"][0] > 0 and d["p"] < 0.05, m
    same = paired_diff(a["samples"]["auroc_kle"], b["samples"]["auroc_kle"],
                       a["point"]["auroc_kle"], b["point"]["auroc_kle"])
    assert same["diff"] == 0.0 and same["p"] == 1.0              # KLE does not depend on the featurizer
    with pytest.raises(ValueError):
        downstream_metrics(g, recs, kle, idx=a["idx"][:, :50], cv_repeats=2)


def test_bootstrap_resamples_questions_not_rows():
    rng = np.random.default_rng(0)
    sizes = [200] + [10] * 20                                    # one question holds half the rows
    offs = rng.normal(size=len(sizes)) * 3                       # rows of a question move together
    q_of = np.repeat(np.arange(len(sizes)), sizes)
    g = offs[q_of] + 0.1 * rng.normal(size=len(q_of))
    rows_by_q = [np.flatnonzero(q_of == q) for q in range(len(sizes))]
    idx_q = boot_indices(len(sizes), 1000, 0)
    cluster = boot_samples(lambda b: g[np.concatenate([rows_by_q[q] for q in b])].mean(), idx_q)
    idx_r = boot_indices(len(g), 1000, 0)
    naive = boot_samples(lambda b: g[b].mean(), idx_r)
    wc, wn = np.diff(ci95(cluster))[0], np.diff(ci95(naive))[0]
    assert wc > 3 * wn
    assert idx_q.shape == (1000, 21) and idx_q.max() == 20 and idx_q.min() == 0
    assert np.array_equal(idx_q, boot_indices(len(sizes), 1000, 0))      # shared = reproducible
    assert ci95([np.nan, np.nan]) != ci95([1.0, 2.0]) and np.isnan(ci95([np.nan])[0])
    assert cohens_d([1.0, 2.0, 3.0], [0.0, 1.0, 2.0]) == pytest.approx(1.0)


def test_kle_io_readers(tmp_path):
    unc = {"uncertainty_measures": {"semantic_entropy": [0.1, 4e-16, -4e-16],
                                    "kernels": {"heat": {"t=0.3": [1.0, 2.0, 3.0]}},
                                    "name_list": ["a", "b"]}, "semantic_ids": [[0, 1]]}
    run = tmp_path / "run" / "files"
    run.mkdir(parents=True)
    with open(run / "uncertainty_measures.pkl", "wb") as f:
        pickle.dump(unc, f)
    files = kle_io.find_run_files(tmp_path / "run")
    assert set(files) == {"uncertainty"}
    tab = kle_io.measure_table(kle_io.load_uncertainty(files["uncertainty"]))
    assert set(tab) == {"semantic_entropy", "kernels/heat/t=0.3"}
    assert tab["semantic_entropy"] == [0.1, 0.0, 0.0]            # float noise snapped to exact ties
    assert str(tab["semantic_entropy"][2]) == "0.0"
    assert kle_io.find_run_files(tmp_path / "nothing") == {}

    out = tmp_path / "out"
    out.mkdir()
    recs = [_rec(0, 0, -1, "Who?", 1.0), _rec(1, 0, 0, "Who?", 0.0)]
    (out / "records.json").write_text(json.dumps(recs))
    assert kle_io.load_records(out)[1]["accuracy"] == 0.0
    lab = out / "labels.json"
    lab.write_text(json.dumps({"labels": {"id0|-1": 0, "id0|0": 1}}))
    got = kle_io.load_records(out, lab)
    assert [r["accuracy"] for r in got] == [0.0, 1.0]
    assert [r["accuracy_squad"] for r in got] == [1.0, 0.0]
    lab.write_text(json.dumps({"labels": {"id0|-1": 0}}))        # partial labels are refused
    with pytest.raises(SystemExit):
        kle_io.load_records(out, lab)
    assert kle_io.label_key("id0", -1) == "id0|-1"
    assert kle_io.duplicate_qindices(recs + [_rec(2, 1, 0, "who? ", 1.0)]) == {1}


def test_holm_adjustment():
    p = np.array([0.01, 0.04, 0.03, np.nan, 0.5])
    h = holm(p)
    # sorted: 0.01*4, 0.03*3, 0.04*2, 0.5*1, made monotone and capped at 1
    assert np.allclose(h[[0, 2, 1, 4]], [0.04, 0.09, 0.09, 0.5]) and np.isnan(h[3])
    assert (holm([0.5, 0.6, 0.9]) == 1.0).all() and holm([]).shape == (0,)
    assert (h[np.isfinite(h)] >= p[np.isfinite(p)]).all()


def test_holm_floor_is_reached_and_never_undercut():
    """With B resamples p_boot >= 2 / (B + 1); a family of m rows then has p_holm >= m times
    that. The planned downstream run (10 featurizer pairs x 4 layer sets x 7 metrics = 280
    rows, 2,000 resamples) cannot give p_holm below 0.28: the floor must be reported."""
    from bsf_text.stats import holm_floor
    assert holm_floor(280, 2000) == pytest.approx(280 * 2 / 2001) and holm_floor(280, 2000) > 0.05
    assert holm_floor(280, 20000) < 0.05 and holm_floor(10 ** 6, 100) == 1.0
    assert np.isnan(holm_floor(0, 2000))
    B, m = 200, 30
    rng = np.random.default_rng(0)
    ps = []
    for j in range(m):                       # the strongest possible evidence in every row
        a = rng.normal(5.0, 0.01, B)
        ps.append(paired_diff(a, np.zeros(B), 5.0, 0.0)["p"])
    assert min(ps) == pytest.approx(2 / (B + 1))
    assert holm(ps).min() == pytest.approx(holm_floor(m, B)) and holm(ps).min() > 0.05
