"""Matched-input transfer probe on synthetic caches (CPU)."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from bsf_text.bsf import BSFCodec, build_bsf, save_checkpoint, save_manifest, sha256_file
from bsf_text.featurizers import BSFFeaturizer, RawFeaturizer, load_featurizer, parse_spec
from bsf_text.probe_transfer import (allowed_kinds, cdla_unit_scores, effect_scores, featurizer_inputs,
                                     fit_eval, load_residuals, pick_inputs, pooled_features, run_transfer)
from bsf_text.stage2_cdla import cdla_block_scores, contrast_vector, pick_tokens

D, L = 16, 3
ROOT = Path(__file__).resolve().parents[1]


def _cfg(seed=0):
    probe = SimpleNamespace(penalty="l1", solver="liblinear", C=0.1, max_iter=1000, tol=1e-4,
                            class_weight="balanced", cv_folds=5,
                            C_search=SimpleNamespace(low=1e-2, high=1e2, n=4, log=True))
    return SimpleNamespace(probe=probe, seed=seed)


def _bsf(S, G, l0=3, seed=0, name="f"):
    torch.manual_seed(seed)
    model, _ = build_bsf("vanilla", D, G, S, l0)
    return BSFFeaturizer(BSFCodec(model, torch.zeros(D), 1.0, "vanilla", device="cpu"), name)


def _data(n=240, seed=0, shift=0.0):
    """Residuals [n, L, d] whose first two dimensions carry the label at every layer."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.5).astype(int)
    X = rng.normal(size=(n, L, D)).astype(np.float32)
    X[:, :, 0] += 2.0 * y[:, None] + shift
    X[:, :, 1] -= 1.5 * y[:, None]
    split = np.array(["train"] * int(0.6 * n) + ["val"] * int(0.2 * n) + ["test"] * (n - int(0.8 * n)))
    return X, y, split


def test_matched_input_counts():
    sc = np.random.default_rng(0).random(500)
    cols, n = pick_inputs(sc, 4, "coords", 100)
    assert n == 100 and len(cols) == 100 and len(set((cols // 4).tolist())) == 25
    top = np.argsort(-sc)[:25]
    assert sorted(set((cols // 4).tolist())) == sorted(top.tolist())
    assert sorted(cols.tolist()) == sorted((top[:, None] * 4 + np.arange(4)).ravel().tolist())
    cols, n = pick_inputs(sc, 4, "norm", 100)
    assert n == 100 and cols.tolist() == np.argsort(-sc, kind="stable")[:100].tolist()
    cols, n = pick_inputs(sc, 8, "coords", 100)
    assert n == 96 and len(set((cols // 8).tolist())) == 12              # 100 // 8 units
    cols, n = pick_inputs(np.random.default_rng(1).random(3584), 1, "coords", 100)   # raw
    assert n == 100 and len(set(cols.tolist())) == 100
    assert pick_inputs(sc[:30], 1, "norm", 100)[1] == 30                  # not more than exist
    with pytest.raises(ValueError):
        pick_inputs(sc, 4, "blocks", 100)
    assert allowed_kinds(RawFeaturizer(D)) == ("coords",)
    assert allowed_kinds(_bsf(4, 8)) == ("norm", "coords") == allowed_kinds(_bsf(1, 8))
    relu = SimpleNamespace(sparse=True, unit_size=1, signed=False)        # Gemma Scope, relu_topk
    assert allowed_kinds(relu) == ("norm",)


def test_effect_scores_planted():
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.5).astype(int)
    F = rng.normal(size=(400, 12)) * (rng.random((400, 12)) < 0.5)
    F[:, 5] = 3.0 * y + 0.3 * rng.normal(size=400)                       # the informative column
    F[:, 7] = 0.0
    F[:3, 7] = [50.0, 60.0, 70.0]                                         # 3 non-zero rows: too few
    y[:3] = 1
    for M in (F, sp.csr_matrix(F)):
        s = effect_scores(M, y, min_active=5)
        assert int(s.argmax()) == 5 and s[7] == 0.0 and s.shape == (12,)
    a, b = F[y == 1, 5], F[y == 0, 5]
    want = abs(a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    assert effect_scores(F, y)[5] == pytest.approx(want, rel=1e-9)
    assert np.allclose(effect_scores(F, y), effect_scores(sp.csr_matrix(F), y))
    assert effect_scores(F, y, min_active=1)[7] > 0


def test_pooled_features_shapes():
    X, _, _ = _data(50)
    f = _bsf(4, 8)
    norm, coords = pooled_features(f, X[:, 0], batch=16)
    assert sp.issparse(norm) and norm.shape == (50, 8) and coords.shape == (50, 32)
    z = f.encode(torch.from_numpy(X[:, 0]))
    assert np.allclose(norm.toarray(), z.norm(dim=-1).numpy(), atol=1e-6)
    assert np.allclose(coords.toarray(), z.reshape(50, 32).numpy(), atol=1e-6)
    norm, coords = pooled_features(RawFeaturizer(D), X[:, 0])
    assert norm is None and np.array_equal(coords, X[:, 0].astype(np.float64))


def test_selection_uses_train_only():
    X, y, split = _data()
    Xo, yo, _ = _data(100, seed=1)
    loaders = {"bsf": lambda l: _bsf(2, 12, seed=l), "raw": lambda l: RawFeaturizer(D)}
    kw = dict(layers=[0, 1, 2], n_inputs=(8,), seeds=(0,), boot=20, dense_reference=False,
              log=lambda s: None)
    a = run_transfer(_cfg(), loaders, X_id=X, y=y, split=split, X_ood=Xo, y_ood=yo, **kw)
    y2 = y.copy()
    y2[split != "train"] = 1 - y2[split != "train"]                       # change val and test labels
    b = run_transfer(_cfg(), loaders, X_id=X, y=y2, split=split, X_ood=Xo, y_ood=1 - yo, **kw)
    assert set(a["selected"]) == {("bsf", "norm", 8), ("bsf", "coords", 8), ("raw", "coords", 8)}
    for k in a["selected"]:
        assert np.array_equal(a["selected"][k], b["selected"][k]), k
    y3 = y.copy()
    y3[split == "train"] = np.random.default_rng(5).permutation(y3[split == "train"])
    c = run_transfer(_cfg(), loaders, X_id=X, y=y3, split=split, X_ood=Xo, y_ood=yo, **kw)
    assert not np.array_equal(a["selected"][("raw", "coords", 8)], c["selected"][("raw", "coords", 8)])
    raw_cols = set((a["selected"][("raw", "coords", 8)] % D).tolist())
    assert {0, 1} <= raw_cols                                             # the planted dimensions


def test_fixed_seed_reproducible():
    X, y, split = _data()
    Xo, yo, _ = _data(100, seed=1, shift=0.5)
    tr, te = split != "test", split == "test"
    f = lambda seed: fit_eval(X[tr, 0], y[tr], X[te, 0], y[te], Xo[:, 0], yo, _cfg(), seed)
    a, b = f(3), f(3)
    assert (a["C"], a["cv_auc"], a["id_auc"], a["ood_auc"]) == (b["C"], b["cv_auc"], b["id_auc"], b["ood_auc"])
    assert np.array_equal(a["scores_id"], b["scores_id"])
    assert a["id_auc"] > 0.85 and a["ood_auc"] > 0.85 and 0 < a["n_nonzero"] <= D
    assert a["id"]["auc"] == pytest.approx(100 * a["id_auc"], abs=1e-6)   # the pipeline's own metric
    assert f(4)["cv_auc"] != a["cv_auc"]                                  # the seed moves the CV split


def _write_cache(root, name, X, y, split):
    """The pipeline's cache layout: <name>.jsonl and acts/<name>/<id>.npz [n_layers, T, d]."""
    rng = np.random.default_rng(0)
    d = root / "artifacts" / "acts" / name
    d.mkdir(parents=True)
    rows = []
    for i in range(len(X)):
        acts = np.stack([rng.normal(size=(L, D)), X[i]], axis=1).astype(np.float16)   # T = 2
        np.savez(d / f"{name}{i}.npz", acts=acts, gen_ids=np.array([5, 9]), gold_ids=np.array([5, 7]))
        rows.append({"id": f"{name}{i}", "label": int(y[i]), "split": str(split[i])})
    path = root / "artifacts" / f"{name}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path, d, rows


def _manifest(tmp_path, S, G, seed):
    entries = {}
    for layer in range(L):
        torch.manual_seed(seed + layer)
        model, kw = build_bsf("vanilla", D, G, S, 3)
        d = tmp_path / f"bsf_s{S}" / f"layer_{layer:02d}"
        wf = save_checkpoint(d, model, "vanilla", kw, torch.zeros(D), 1.0, {"layer": layer})
        entries[layer] = {"dir": str(d), "weights": wf.name, "sha256": sha256_file(wf)}
    mpath = tmp_path / f"bsf_s{S}.json"
    save_manifest(mpath, {"run_name": f"s{S}", "variant": "vanilla", "n_groups": G, "group_size": S,
                          "l0": 3, "layers": entries})
    return mpath


def test_end_to_end_tiny(tmp_path):
    X, y, split = _data(200)
    Xo, yo, so = _data(80, seed=1, shift=0.3)
    id_path, id_dir, id_rows = _write_cache(tmp_path, "idset", X, y, split)
    _, ood_dir, ood_rows = _write_cache(tmp_path, "oodset", Xo, yo, so)
    layers = [0, 1, 2]
    Xi = load_residuals(id_rows, id_dir, layers, "last")
    assert Xi.shape == (200, L, D) and np.allclose(Xi, X, atol=2e-2)      # the last token, fp16
    assert load_residuals(id_rows[:3], id_dir, [2], "mean").shape == (3, 1, D)
    Xood = load_residuals(ood_rows, ood_dir, layers, "last")
    specs = {"raw": parse_spec("raw:raw"),
             "s1": parse_spec(f"s1:bsf:{_manifest(tmp_path, 1, 24, 0)}"),
             "s4": parse_spec(f"s4:bsf:{_manifest(tmp_path, 4, 6, 10)}")}
    cfg = _cfg()
    cfg.activations = SimpleNamespace(d_model=D)
    loaders = {n: (lambda l, s=s: load_featurizer(s, l, "cpu", cfg=cfg)) for n, s in specs.items()}
    out = run_transfer(cfg, loaders, layers, Xi, y, split, Xood, yo, n_inputs=(8, 16), seeds=(0, 1),
                       boot=50, log=lambda s: None)
    got = {(r["featurizer"], r["kind"], r["n_inputs"], r["seed"]) for r in out["rows"]}
    want = {(f, k, n, s) for f, kinds in (("raw", ["coords"]), ("s1", ["norm", "coords"]),
                                          ("s4", ["norm", "coords"]))
            for k in kinds for n in (8, 16) for s in (0, 1)}
    assert got == want and len(out["rows"]) == len(want)
    by = {(r["featurizer"], r["kind"], r["n_inputs"]): r for r in out["summary"]}
    assert by[("s4", "coords", 8)]["n_inputs_actual"] == 8 and by[("s4", "norm", 16)]["n_inputs_actual"] == 16
    assert len(out["selected"][("s4", "coords", 16)]) == 16
    assert len(set((out["selected"][("s4", "coords", 16)] // 4).tolist())) == 4
    first = {(r["featurizer"], r["kind"], r["n_inputs"]): r for r in out["rows"] if r["seed"] == 0}
    for s in out["summary"]:
        k = (s["featurizer"], s["kind"], s["n_inputs"])
        for sp_name in ("id", "ood"):                                     # the point is the first seed's
            assert s[f"{sp_name}_auc"] == first[k][f"{sp_name}_auc"]      # ... and lies in its interval
            assert 0.0 <= s[f"{sp_name}_ci_lo"] <= s[f"{sp_name}_auc"] <= s[f"{sp_name}_ci_hi"] <= 1.0
            both = [r[f"{sp_name}_auc"] for r in out["rows"]
                    if (r["featurizer"], r["kind"], r["n_inputs"]) == k]
            assert s[f"{sp_name}_seed_mean"] == pytest.approx(np.mean(both))
            assert s[f"{sp_name}_seed_sd"] == pytest.approx(np.std(both, ddof=1))
        assert s["first_seed"] == 0 and s["n_seeds"] == 2
        assert "id_mean" not in s and "id_sd" not in s
    assert by[("raw", "coords", 8)]["id_auc"] > 0.85                      # the planted signal is found
    assert out["raw_full"]["dim"] == L * D and out["raw_full"]["id"]["auc"] > 85
    # only rows of equal requested input count are compared, both splits
    assert all(p["a"] != p["b"] for p in out["paired"])
    assert len(out["paired"]) == 2 * 2 * (5 * 4 // 2)
    assert {p["n_inputs"] for p in out["paired"]} == {8, 16}
    # a row against itself: exactly zero
    same = run_transfer(cfg, {"a": loaders["s4"], "b": loaders["s4"]}, layers, Xi, y, split, Xood, yo,
                        n_inputs=(8,), kinds=("norm",), seeds=(0,), boot=50, dense_reference=False,
                        log=lambda s: None)
    assert len(same["paired"]) == 2
    for p in same["paired"]:
        assert p["diff"] == 0.0 and p["ci_lo"] == 0.0 and p["ci_hi"] == 0.0 and p["p_boot"] == 1.0


def test_cdla_unit_scores_random_unembedding(tmp_path):
    X, y, split = _data(12)
    _, actdir, rows = _write_cache(tmp_path, "c", X, y, split)
    f = _bsf(2, 8)
    W_U = torch.randn(30, D, generator=torch.Generator().manual_seed(0))
    got = cdla_unit_scores(f, rows[:5], actdir, 1, W_U, "divergence")
    want = torch.zeros(8)
    for r in rows[:5]:
        z = np.load(actdir / f"{r['id']}.npz")
        j, tw, tc = pick_tokens(z["gen_ids"], z["gold_ids"], "divergence")
        assert (j, tw, tc) == (1, 9, 7)
        code = f.encode(torch.from_numpy(z["acts"][1, j].astype(np.float32)))
        want += cdla_block_scores(code, f.W_units, contrast_vector(W_U, tw, tc)).abs()
    assert np.allclose(got, (want / 5).numpy(), atol=1e-6) and (got > 0).sum() <= 8
    fi = featurizer_inputs(lambda l: _bsf(2, 8, seed=l), [0, 1], X[:, :2], X[:, :2], y,
                           split == "train", select="cdla", cdla=lambda ft, l: np.arange(8.0) + l)
    assert fi["scores"]["norm"].tolist() == list(range(8)) + list(range(1, 9))
    assert fi["mats"]["id"]["norm"].shape == (12, 16) and fi["mats"]["id"]["coords"].shape == (12, 32)


def test_raw_full_reference_has_fraction_aurocs(tmp_path):
    """The dense reference row comes from the pipeline's metrics, which are in percent. It
    must also carry id_auc / ood_auc as fractions, like every other row of the output."""
    X, y, split = _data(200)
    Xo, yo, _ = _data(80, seed=1, shift=0.3)
    cfg = _cfg()
    cfg.activations = SimpleNamespace(d_model=D)
    raw = parse_spec("raw:raw")
    out = run_transfer(cfg, {"raw": lambda l: load_featurizer(raw, l, "cpu", cfg=cfg)}, [0, 1, 2],
                       X, y, split, Xo, yo, n_inputs=(8,), seeds=(0,), boot=20, log=lambda s: None)
    ref = out["raw_full"]
    assert 0.0 <= ref["id_auc"] <= 1.0 and 0.0 <= ref["ood_auc"] <= 1.0
    assert ref["id_auc"] == pytest.approx(ref["id"]["auc"] / 100)
    assert ref["ood_auc"] == pytest.approx(ref["ood"]["auc"] / 100) and "percent" in ref["units"]
    assert ref["id_auc"] > 0.85 and abs(ref["id_auc"] - out["summary"][0]["id_auc"]) < 0.2
