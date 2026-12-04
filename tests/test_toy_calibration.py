"""The calibration on synthetic data with a known answer (CPU)."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from bsf_text.block_rank import LineMoments, gram_sqrt
from bsf_text.toy_calibration import (CAPTURE_MIN, REGIMES, ROW_KEYS, WORLDS, capture_matrix,
                                      make_world, plane_capture, run_world, train_featurizer, verdict)

REPO = Path(__file__).resolve().parents[1]


def test_worlds_are_seeded_and_have_the_planted_structure():
    for kind, m in (("lines", 0), ("circles", 2), ("spheres", 3)):
        w = make_world(kind, d=24, n_features=40, n_planted=5, seed=3)
        x = w.sample(500, 1)
        assert x.shape == (500, 24) and torch.equal(x, w.sample(500, 1))
        assert not torch.equal(x, w.sample(500, 2))
        assert torch.allclose(w.feats.norm(dim=1), torch.ones(40), atol=1e-5)
        assert float(w.p.sum()) == pytest.approx(6.0, rel=1e-4)
        if m == 0:
            assert w.planes is None
        else:
            assert w.planes.shape == (5, m, 24)
            eye = torch.eye(m).expand(5, m, m)
            assert torch.allclose(w.planes @ w.planes.transpose(1, 2), eye, atol=1e-5)
    with pytest.raises(ValueError):
        make_world("tori")
    # the planted part alone: points in the plane at the planted radius, when on
    w = make_world("circles", d=16, n_features=4, n_planted=1, planted_rate=1.0, planted_amp=2.0,
                   noise=0.0, seed=0)
    w.line_scale = 0.0
    r = (w.sample(2000, 0) @ w.planes[0].t()).norm(dim=1)
    assert float(r.mean()) == pytest.approx(2.0 * np.exp(0.15 ** 2 / 2), rel=0.02)
    assert assert_in_plane(w.sample(100, 0), w.planes[0])


def assert_in_plane(x, F):
    return torch.allclose(x, (x @ F.t()) @ F, atol=1e-5)


def test_capture_known_answers():
    g = torch.Generator().manual_seed(0)
    planes = torch.linalg.qr(torch.randn(3, 12, 2, generator=g))[0].transpose(1, 2)   # [3, 2, 12]
    other = torch.nn.functional.normalize(torch.randn(4, 2, 12, generator=g), dim=-1)
    W = other.clone()
    W[1] = torch.tensor([[0.6, 0.8], [1.0, 0.0]]) @ planes[0]            # same plane, skew atoms
    W[2, 0] = planes[1][0]                                              # half of plane 1
    cap = capture_matrix(W, planes)
    assert cap.shape == (3, 4) and float(cap[0, 1]) == pytest.approx(1.0, abs=1e-6)
    assert 0.5 <= float(cap[1, 2]) < CAPTURE_MIN and float(cap[2].max()) < CAPTURE_MIN
    best = plane_capture(W, planes)
    assert torch.allclose(best, cap.max(1).values)
    # a block of size 4 that holds the plane and two other directions still captures it
    W4 = torch.cat([planes[2], other[0]]).unsqueeze(0)
    assert float(plane_capture(W4, planes)[2]) == pytest.approx(1.0, abs=1e-6)
    # S = 1: the two best single units stand in for a block
    W1 = torch.cat([planes[0], other.reshape(-1, 12)]).unsqueeze(1)
    c1 = plane_capture(W1, planes)
    assert float(c1[0]) == pytest.approx(1.0, abs=1e-6) and float(c1[1]) < CAPTURE_MIN


def test_presence_counts_strong_readouts():
    """presence = (strong and on) / strong, strong = un-gated output norm >= 0.5 x rms."""
    lm = LineMoments(2, 2)
    L = gram_sqrt(torch.eye(2).expand(2, 2, 2).clone())
    a = torch.tensor([[[2.0, 0.0], [0.1, 0.0]],      # unit 0 strong and on; unit 1 weak
                      [[0.0, 2.0], [1.0, 0.0]],      # unit 0 strong and on; unit 1 strong, OFF
                      [[0.3, 0.0], [0.0, 1.0]],      # unit 0 weak;          unit 1 strong and on
                      [[1.5, 0.0], [0.0, 0.9]]])     # unit 0 strong, OFF;   unit 1 strong and on
    on = torch.tensor([[True, False], [True, False], [False, True], [False, True]])
    lm.update_presence(a, on, L, torch.tensor([2.0, 1.0], dtype=torch.float64))
    assert lm.big.tolist() == [3.0, 3.0] and lm.big_on.tolist() == [2.0, 2.0]


def _row(**kw):
    r = dict.fromkeys(ROW_KEYS)
    r.update(kw)
    return r


def test_verdict_logic():
    def cell(tr_l, tr_c, truth, un_c):
        rows = []
        for world, role, stat, t in (("lines", "trained", tr_l, 0.0), ("circles", "trained", tr_c, truth),
                                     ("lines", "untrained", 0.0, 0.0), ("circles", "untrained", un_c, 0.0),
                                     ("circles", "random_sparse", 0.9, 0.0),          # not like for like
                                     ("spheres", "trained", 0.9, 0.0)):               # not in the verdict
            rows.append(_row(regime="uncrowded", world=world, role=role, S=2, frac_continuous=stat,
                             frac_present_continuous=stat, true_frac_planted=t, recall=1.0))
        return verdict(rows, tol=0.1)
    good = cell(0.02, 0.27, 0.25, 0.05)
    assert good["passing"] == ["uncrowded/S2/frac_continuous", "uncrowded/S2/frac_present_continuous"]
    c = good["cells"]["uncrowded/S2/frac_continuous"]
    assert c["max_abs_error"] == pytest.approx(0.05) and c["worst_row"] == "untrained_circles"
    bad = cell(0.02, 0.27, 0.25, 0.6)                 # the untrained BSF reads high: fails
    assert bad["passing"] == [] and bad["cells"]["uncrowded/S2/frac_continuous"]["informative"]
    blind = cell(0.0, 0.0, 0.0, 0.0)                  # nothing to find: right, but not informative
    k = blind["cells"]["uncrowded/S2/frac_continuous"]
    assert not k["informative"] and not k["passes"] and k["max_abs_error"] == 0.0
    assert not cell(0.5, 0.25, 0.25, 0.0)["passing"]  # high in the world without circles


def test_calibration_uncrowded_block_size_2():
    """The one setting where a statistic of script 11 is right: little superposition, S = 2.
    `frac_present_continuous` equals the true share of circle blocks (0 in the world with
    lines only) for the trained BSF and its like-for-like controls; `frac_continuous` does
    not: an untrained BSF reads high although it holds no circle."""
    rows = []
    for kind in ("lines", "circles"):
        rows += run_world(kind, "uncrowded", sizes=(2,), n_train=30000, n_test=10000, steps=1500,
                          log=lambda s: None)
    by = {(r["world"], r["role"]): r for r in rows}
    assert {r["role"] for r in rows} == {"trained_s1", "trained", "untrained", "random_sparse",
                                         "random_dense", "coactive_sparse", "coactive_dense"}
    tl, tc = by[("lines", "trained")], by[("circles", "trained")]
    assert tl["true_frac_planted"] == 0.0 and tl["frac_present_continuous"] <= 0.05
    assert tc["true_frac_planted"] > 0.2 and tc["frac_planes_recovered"] > 0.8
    assert abs(tc["frac_present_continuous"] - tc["true_frac_planted"]) <= 0.05
    assert tc["precision"] >= 0.9 and tc["recall"] >= 0.9
    for world in ("lines", "circles"):
        for role in ("untrained", "random_dense", "coactive_dense"):
            r = by[(world, role)]
            assert abs(r["frac_present_continuous"] - r["true_frac_planted"]) <= 0.1, r
        for role in ("random_sparse", "coactive_sparse"):       # sparse codes never read continuous
            assert by[(world, role)]["frac_continuous"] <= by[(world, role)]["true_frac_planted"] + 0.02
    un = by[("circles", "untrained")]
    assert un["true_frac_planted"] == 0.0 and un["frac_continuous"] > 0.4
    v = verdict(rows)
    assert v["passing"] == ["uncrowded/S2/frac_present_continuous"]
    assert v["cells"]["uncrowded/S2/frac_continuous"]["max_abs_error"] > 0.4
    assert by[("circles", "trained_s1")]["frac_planes_recovered"] > 0.8   # the SAE spans them too


def test_trained_featurizer_is_the_repo_trainer_and_seeded():
    w = make_world("lines", d=16, n_features=32, seed=0)
    X = w.sample(4000, 1)
    state = torch.get_rng_state()
    a, b = train_featurizer(X, 16, 2, 2, steps=40, seed=1), train_featurizer(X, 16, 2, 2, steps=40, seed=1)
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(a.W_units, b.W_units) and (a.n_units, a.unit_size) == (16, 2)
    assert not torch.equal(a.W_units, train_featurizer(X, 16, 2, 2, steps=40, seed=2).W_units)
    assert int((a.encode(X[:50]).norm(dim=-1) > 0).sum(1).max()) == 2


def test_script_16_end_to_end(tmp_path):
    out = tmp_path / "toy"
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "16_toy_calibration.py"), "--worlds",
                        "lines,circles", "--regimes", "uncrowded", "--sizes", "2", "--steps", "200",
                        "--train-tokens", "6000", "--test-tokens", "4000", "--out", str(out)],
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0, r.stderr[-2000:]
    doc = json.loads((out / "toy_calibration.json").read_text())
    assert set(doc) == {"config", "definitions", "rows", "verdict"}
    assert set(doc["verdict"]["cells"]) == {"uncrowded/S2/frac_continuous",
                                            "uncrowded/S2/frac_present_continuous"}
    rows = list(csv.DictReader(open(out / "toy_calibration.csv")))
    assert len(rows) == len(doc["rows"]) == 14 and set(rows[0]) == set(ROW_KEYS)
    assert (out / "toy_calibration.png").stat().st_size > 5000
    assert "NaN" not in (out / "toy_calibration.json").read_text()
    assert set(REGIMES) == {"uncrowded", "crowded"} and WORLDS == ("lines", "circles", "spheres")
