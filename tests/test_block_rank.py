"""Block effective dimension and the line index on planted codes (CPU)."""
import math

import pytest
import torch

from bsf_text.block_rank import (LineMoments, Moments, PseudoBlocks, accumulate, analyse_layer,
                                 coactive_groups, cooccurrence, effective_dims, gram_sqrt,
                                 random_groups, summarize, summarize_units, whitener)
from bsf_text.bsf import BSFCodec, build_bsf
from bsf_text.featurizers import BSFFeaturizer, Featurizer

D = 16


def _one_block(z, atoms, min_count=100, floor=1e-3):
    """Statistics of a single block with codes z [n, S] and atoms [S, d] (both passes)."""
    W = atoms.unsqueeze(0)
    L = gram_sqrt(W)
    idx = torch.zeros(len(z), dtype=torch.long)
    m = Moments(1, z.shape[1])
    m.update(idx, z, L)
    lm = LineMoments(1, z.shape[1])
    lm.update(idx, z, whitener(m, L, floor))
    return {k: float(v[0]) for k, v in effective_dims(m, L, min_count, lm).items()}


def _orthonormal(S, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(D, S, generator=g))[0].t()


def _circle(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    th = torch.rand(n, generator=g) * 2 * math.pi
    return torch.stack([th.cos(), th.sin()], 1)


def test_planted_circle_block_dim_2():
    r = _one_block(_circle(4000), _orthonormal(2))
    assert 1.9 <= r["pr_out"] <= 2.05 and 1.9 <= r["sr_out"] <= 2.05
    assert r["dir_dim"] == pytest.approx(2.0, abs=0.05) and abs(r["line_index"]) < 0.1
    assert r["n"] == 4000


def test_planted_sphere_line_index_0():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(6000, 3, generator=g)
    r = _one_block(z, _orthonormal(3))
    assert r["pr_out"] == pytest.approx(3.0, abs=0.1) and abs(r["line_index"]) < 0.1


def test_planted_line_block_dim_1():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(3000, 1, generator=g)                       # signed amplitude
    u = torch.tensor([[0.6, 0.8]])
    r = _one_block(a * u, _orthonormal(2))
    assert r["pr_out"] < 1.05 and r["sr_out"] < 1.05 and r["dir_dim"] < 1.05
    assert math.isnan(r["line_index"])                          # not defined for one direction


@pytest.mark.parametrize("S", [2, 3])
def test_two_lines_have_pr_2_but_line_index_1(S):
    g = torch.Generator().manual_seed(0)
    n = 6000
    which = torch.randint(0, S, (n,), generator=g)
    z = torch.zeros(n, S)
    z[torch.arange(n), which] = torch.randn(n, generator=g) + 2.0
    r = _one_block(z, _orthonormal(S))
    assert r["pr_out"] > S - 0.1 and r["line_index"] > 0.9
    assert r["dir_dim"] == pytest.approx(S, abs=0.1)


def _unit(v):
    return v / v.norm(dim=-1, keepdim=True)


@pytest.mark.parametrize("cos", [0.0, 0.3, 0.5, 0.9])
def test_two_non_orthogonal_lines_are_still_lines(cos):
    """Two features that never fire together, in one block, with atoms at an angle. Without
    whitening the index falls with the angle (cos 0.5: about +0.1, cos 0.9: negative) and
    such a block would be read as one continuous 2-D feature."""
    u = _orthonormal(2)
    atoms = torch.stack([u[0], _unit(cos * u[0] + math.sqrt(1 - cos * cos) * u[1])])
    g = torch.Generator().manual_seed(0)
    n = 8000
    which = torch.rand(n, generator=g) < 0.5
    z = torch.zeros(n, 2)
    z[which, 0] = torch.randn(int(which.sum()), generator=g)
    z[~which, 1] = torch.randn(int((~which).sum()), generator=g)
    r = _one_block(z, atoms)
    assert r["line_index"] == pytest.approx(1.0, abs=0.02)
    # the same when one feature is rarer and stronger than the other
    which = torch.rand(n, generator=g) < 0.2
    z = torch.zeros(n, 2)
    z[which, 0] = 3.0 * torch.randn(int(which.sum()), generator=g)
    z[~which, 1] = torch.randn(int((~which).sum()), generator=g)
    assert _one_block(z, atoms)["line_index"] == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize("ratio", [1.0, 2.0, 4.0])
def test_anisotropic_gaussian_is_continuous(ratio):
    g = torch.Generator().manual_seed(0)
    z = torch.randn(8000, 2, generator=g) * torch.tensor([ratio, 1.0])
    r = _one_block(z, _orthonormal(2))
    assert abs(r["line_index"]) < 0.08                          # one manifold, whatever its shape
    assert r["pr_out"] == pytest.approx((ratio ** 2 + 1) ** 2 / (ratio ** 4 + 1), rel=0.08)
    # ... also when the atoms are far from orthogonal
    u = _orthonormal(2)
    skew = torch.stack([u[0], _unit(0.9 * u[0] + math.sqrt(1 - 0.81) * u[1])])
    assert abs(_one_block(z, skew)["line_index"]) < 0.08


def test_whitening_floor_ignores_an_unused_direction():
    """A line plus a trace of noise across it stays one direction: the noise is not blown up."""
    g = torch.Generator().manual_seed(0)
    z = torch.stack([torch.randn(4000, generator=g), 1e-3 * torch.randn(4000, generator=g)], 1)
    r = _one_block(z, _orthonormal(2))
    assert r["pr_out"] < 1.01 and math.isnan(r["line_index"])
    assert abs(_one_block(z, _orthonormal(2), floor=1e-9)["line_index"]) < 0.1   # floor off: noise counts
    W = _orthonormal(2).unsqueeze(0)
    L = gram_sqrt(W)
    m = Moments(1, 2)
    m.update(torch.zeros(4000, dtype=torch.long), z, L)
    T = whitener(m, L)
    w = z.double() @ T[0]
    cov = w.t() @ w / len(w)
    assert torch.allclose(cov.diagonal().sort().values, torch.tensor([0.0, 1.0], dtype=cov.dtype), atol=1e-6)
    assert torch.equal(whitener(Moments(1, 2), L), torch.zeros(1, 2, 2, dtype=L.dtype))   # never fired


def test_output_metric_differs_from_code_space():
    u = _orthonormal(2)
    eps = 0.05
    atoms = torch.stack([u[0], (u[0] + eps * u[1]) / math.sqrt(1 + eps * eps)])   # nearly collinear
    z = _circle(4000)
    r = _one_block(z, atoms)
    assert r["pr_code"] > 1.9 and r["pr_out"] < 1.1
    out = (z @ atoms).double()                                  # the block's write, in R^d
    lam = torch.linalg.eigvalsh(out.t() @ out / len(out)).clamp_min(0)
    assert r["pr_out"] == pytest.approx(float(lam.sum() ** 2 / (lam ** 2).sum()), rel=1e-6)
    assert r["sr_out"] == pytest.approx(float(lam.sum() / lam.max()), rel=1e-6)
    c = out - out.mean(0)
    lam_c = torch.linalg.eigvalsh(c.t() @ c / len(c)).clamp_min(0)
    assert r["pr_out_centered"] == pytest.approx(float(lam_c.sum() ** 2 / (lam_c ** 2).sum()), rel=1e-6)


def test_grassmannian_gram_is_identity():
    torch.manual_seed(0)
    model, _ = build_bsf("grassmannian", D, 6, 3, 2)
    f = BSFFeaturizer(BSFCodec(model, torch.zeros(D), 1.0, "grassmannian", device="cpu"))
    L = gram_sqrt(f.W_units)
    assert torch.allclose(L, torch.eye(3, dtype=L.dtype).expand(6, 3, 3), atol=1e-5)
    model, _ = build_bsf("vanilla", D, 6, 3, 2)                 # unit norm, not orthogonal
    W = BSFCodec(model, torch.zeros(D), 1.0, "vanilla", device="cpu").W_dec_blocks
    L = gram_sqrt(W)
    assert torch.allclose(L @ L, torch.einsum("gsd,gtd->gst", W.double(), W.double()), atol=1e-6)
    z = torch.randn(6, 3, dtype=torch.float64)
    assert torch.allclose(torch.einsum("gs,gst->gt", z, L).norm(dim=-1),
                          torch.einsum("gs,gsd->gd", z, W.double()).norm(dim=-1), atol=1e-6)


def test_min_count_excludes():
    r = _one_block(_circle(50), _orthonormal(2), min_count=100)
    assert r["n"] == 50 and all(math.isnan(r[k]) for k in ("pr_out", "sr_out", "pr_code", "line_index"))
    assert not math.isnan(_one_block(_circle(50), _orthonormal(2), min_count=50)["pr_out"])
    s = summarize(torch.tensor([float("nan"), 1.0, 2.0, 3.0]))
    assert (s["n_units"], s["n_used"], s["mean"], s["q50"]) == (4, 3, 2.0, 2.0)
    assert s["frac_gt_1p5"] == pytest.approx(2 / 3) and s["frac_gt_2p5"] == pytest.approx(1 / 3)
    assert summarize(torch.tensor([float("nan")]))["mean"] is None


def test_moments_streaming_equals_batch():
    torch.manual_seed(0)
    G, S, n = 5, 3, 400
    W = torch.randn(G, S, D)
    L = gram_sqrt(W)
    idx, z = torch.randint(0, G, (n,)), torch.randn(n, S)
    full, half = Moments(G, S), Moments(G, S)
    full.update(idx, z, L)
    half.update(idx[:150], z[:150], L)
    half.update(idx[150:], z[150:], L)
    half.update(idx[:0], z[:0], L)                              # an empty chunk is fine
    for k in ("n", "s1", "s2", "u2"):
        assert torch.allclose(getattr(full, k), getattr(half, k), rtol=1e-5, atol=1e-6), k
    T = whitener(full, L)
    assert torch.allclose(T, whitener(half, L), rtol=1e-6, atol=1e-8)
    lf, lh = LineMoments(G, S), LineMoments(G, S)
    lf.update(idx, z, T)
    lh.update(idx[:150], z[:150], T)
    lh.update(idx[150:], z[150:], T)
    lh.update(idx[:0], z[:0], T)
    for k in ("n", "q2", "q4"):
        assert torch.allclose(getattr(lf, k), getattr(lh, k), rtol=1e-5, atol=1e-6), k
    a, b = effective_dims(full, L, 10, lf), effective_dims(half, L, 10, lh)
    for k in a:
        assert torch.allclose(a[k], b[k], rtol=1e-4, atol=1e-5, equal_nan=True), k
    assert torch.isfinite(a["line_index"]).all()
    assert torch.isnan(effective_dims(full, L, 10)["line_index"]).all()   # needs the second pass


def test_random_groups_partition():
    alive = torch.tensor([3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377])
    g = random_groups(alive, 3, seed=1)
    assert g.shape == (3, 3) and len(set(g.flatten().tolist())) == 9
    assert set(g.flatten().tolist()) <= set(alive.tolist())
    assert torch.equal(g, random_groups(alive, 3, seed=1))
    assert not torch.equal(g, random_groups(alive, 3, seed=2))


class _S1(Featurizer):
    """S=1 featurizer whose codes are given directly (x = codes). Atoms: orthonormal by
    default, or random unit vectors in `d` dimensions (not orthogonal)."""
    kind, unit_size, sparse = "test", 1, True

    def __init__(self, n, d=None, seed=0):
        self.name, self.n_units, self.d_model = "s1", n, d or n
        if d is None:
            self._W = torch.eye(n).unsqueeze(1)
        else:
            W = torch.randn(n, d, generator=torch.Generator().manual_seed(seed))
            self._W = (W / W.norm(dim=1, keepdim=True)).unsqueeze(1)

    def encode(self, x):
        return x.unsqueeze(-1)

    @property
    def W_units(self):
        return self._W


def _pair_codes(n=4000, n_units=12, partners=True, seed=0):
    """Each token fires one pair (2k, 2k+1) together (partners) or one single unit."""
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(n, n_units)
    rows = torch.arange(n)
    if partners:
        k = torch.randint(0, n_units // 2, (n,), generator=g)
        x[rows, 2 * k] = torch.randn(n, generator=g)
        x[rows, 2 * k + 1] = torch.randn(n, generator=g)
    else:
        x[rows, torch.randint(0, n_units, (n,), generator=g)] = torch.randn(n, generator=g) + 2.0
    return x


def test_coactive_groups_pair_planted_partners():
    f = _S1(12)
    x = _pair_codes(partners=True)
    fire = (x != 0).sum(0)
    order = fire.argsort(descending=True)
    cooc = cooccurrence(f, x, order, chunk=512)
    assert torch.equal(cooc.diagonal().long(), fire[order])
    groups = coactive_groups(cooc, order, 2)
    assert groups.shape == (6, 2)
    assert sorted(tuple(sorted(p)) for p in groups.tolist()) == [(2 * k, 2 * k + 1) for k in range(6)]
    g3 = coactive_groups(cooc, order, 3)
    assert g3.shape == (4, 3) and len(set(g3.flatten().tolist())) == 12


@pytest.mark.parametrize("S", [2, 4])
def test_pseudo_blocks_of_independent_features_are_lines(S):
    """Random groups of S=1 units that never co-fire, with RANDOM unit atoms in 8 dimensions
    (cosines up to about 0.9 inside a group): each pseudo-block is S separate lines."""
    f = _S1(12, d=8, seed=3)
    W = f.W_units[:, 0]
    pb = PseudoBlocks(f, torch.arange(12).view(12 // S, S), "groups")
    cos = (pb.W_units @ pb.W_units.transpose(1, 2) - torch.eye(S)).abs().max()
    assert cos > 0.5                                             # far from orthogonal
    x = _pair_codes(n=12000, partners=False)
    assert pb.encode(x).shape == (12000, 12 // S, S) and pb.W_units.shape == (12 // S, S, 8)
    L = gram_sqrt(pb.W_units)
    m, lm = accumulate(pb, x, chunk=512, L=L)
    r = effective_dims(m, L, min_count=100, line=lm)
    assert (r["line_index"] > 0.9).all() and (r["line_index"] < 1.1).all()
    assert (r["pr_out"] > 1.0).all() and W.shape == (12, 8)


def test_pseudo_blocks_of_cofiring_features_are_not_lines():
    """The same kind of pairs, but both members fire together with independent signed
    amplitudes: a 2-D cloud, not two lines."""
    f = _S1(12, d=8, seed=3)
    pb = PseudoBlocks(f, torch.arange(12).view(6, 2), "pairs")
    L = gram_sqrt(pb.W_units)
    m, lm = accumulate(pb, _pair_codes(n=12000, partners=True), chunk=512, L=L)
    r = effective_dims(m, L, min_count=100, line=lm)
    assert (r["line_index"].abs() < 0.15).all()
    m2, none = accumulate(pb, _pair_codes(partners=True), chunk=512, L=L, line=False)
    assert none is None and torch.isnan(effective_dims(m2, L, 100)["line_index"]).all()


def test_analyse_layer_adds_controls():
    torch.manual_seed(0)
    model, _ = build_bsf("vanilla", D, 8, 2, 2)
    blocks = BSFFeaturizer(BSFCodec(model, torch.zeros(D), 1.0, "vanilla", device="cpu"), "bsf2")
    s1 = _S1(D)                                   # no un-gated codes: sparse controls only
    x = torch.randn(3000, D) * (torch.rand(3000, D) < 0.3)
    sizes = {}
    out = analyse_layer([blocks, s1], x, control_from=s1, control_top=16, min_count=50, seed=0,
                        sizes=sizes)
    assert set(out) == {"bsf2", "untrained_bsf2", "random_sparse_S2", "coactive_sparse_S2"}
    assert sizes == {k: 2 for k in out}
    assert out["bsf2"]["pr_out"].shape == (8,) and out["random_sparse_S2"]["pr_out"].shape == (8,)
    assert torch.isfinite(out["bsf2"]["pr_out"]).all()
    assert set(analyse_layer([blocks, s1], x)) == {"bsf2", "untrained_bsf2"}
    assert set(analyse_layer([blocks, s1], x, untrained=False)) == {"bsf2"}
    with pytest.raises(ValueError):
        analyse_layer([blocks], x, control_from=blocks)
    # an S=1 featurizer WITH un-gated codes also gives the dense controls
    m1, _ = build_bsf("vanilla", D, 24, 1, 4)
    sae = BSFFeaturizer(BSFCodec(m1, torch.zeros(D), 1.0, "vanilla", device="cpu"), "sae")
    out = analyse_layer([blocks, sae], x, control_from=sae, control_top=16, min_count=50, seed=0)
    assert set(out) == {"bsf2", "untrained_bsf2", "random_sparse_S2", "coactive_sparse_S2",
                        "random_dense_S2", "coactive_dense_S2"}
    assert torch.isfinite(out["random_dense_S2"]["presence"]).any()


def test_untrained_like_same_shape_and_normalisation():
    from bsf_text.block_rank import untrained_like
    torch.manual_seed(3)
    for variant, S in (("vanilla", 4), ("grassmannian", 3), ("relu_topk", 1)):
        model, _ = build_bsf(variant, D, 6, S, 2)
        mu = torch.randn(D)
        f = BSFFeaturizer(BSFCodec(model, mu, 0.7, variant, device="cpu", layer=5), "t")
        state = torch.get_rng_state()
        u = untrained_like(f, seed=1)
        assert torch.equal(torch.get_rng_state(), state)          # the global RNG is untouched
        assert u.name == "untrained_t" and u.layer == 5 and u.variant == variant
        assert (u.n_units, u.unit_size) == (6, S) and u.codec.scale == 0.7
        assert torch.equal(u.codec.mu, mu) and not torch.equal(u.W_units, f.W_units)
        assert torch.equal(u.W_units, untrained_like(f, seed=1).W_units)      # seeded
        assert not torch.equal(u.W_units, untrained_like(f, seed=2).W_units)
        assert int((u.encode(torch.randn(9, D)).norm(dim=-1) > 0).sum(1).max()) <= 2
    assert untrained_like(_S1(D)) is None


def test_dense_pseudo_blocks_hold_ungated_codes():
    """sparse: a member that did not fire is exactly 0. dense: every member holds its
    un-gated encoder output, on the same tokens (those where any member fires)."""
    torch.manual_seed(0)
    m1, _ = build_bsf("vanilla", D, 12, 1, 2)
    sae = BSFFeaturizer(BSFCodec(m1, torch.randn(D), 1.3, "vanilla", device="cpu"), "sae")
    x = torch.randn(200, D)
    groups = torch.arange(12).view(6, 2)
    sp, de = PseudoBlocks(sae, groups, "s"), PseudoBlocks(sae, groups, "d", dense=True)
    zs, zd, pre = sp.encode(x), de.encode(x), sae.preact(x)[..., 0]
    on = (zs != 0).any(-1)
    assert torch.equal(on, (zd != 0).any(-1)) and on.any() and not on.all()
    assert torch.allclose(zd[on], pre[:, groups][on]) and (zd[~on] == 0).all()
    fired = zs != 0
    assert torch.allclose(zd[fired], zs[fired], atol=1e-6)        # where a unit fired: its code
    assert (zs[on] == 0).any() and not (zd[on] == 0).any()        # dense has no exact zeros
    assert torch.equal(de.preact(x), pre[:, groups]) and "un-gated" in de.describe
    # un-gated codes of the three kinds agree with the gated ones where the unit is on
    raw_like = sae.preact(x)
    z = sae.encode(x)
    assert torch.allclose(raw_like[z != 0], z[z != 0], atol=1e-6)


def _many_blocks(codes, min_count=100):
    """effective_dims of several 2-D blocks (orthonormal atoms), one code set each."""
    G = len(codes)
    W = torch.stack([_orthonormal(2, seed=g) for g in range(G)])
    L = gram_sqrt(W)
    idx = torch.cat([torch.full((len(z),), g, dtype=torch.long) for g, z in enumerate(codes)])
    z = torch.cat(codes)
    m = Moments(G, 2)
    m.update(idx, z, L)
    lm = LineMoments(G, 2)
    lm.update(idx, z, whitener(m, L))
    return effective_dims(m, L, min_count, lm)


def test_nearly_one_dimensional_block_is_not_counted_as_continuous():
    """Whitening hides how little variance a direction carries. One feature with 4% noise
    across it has line index 0, like a circle. It must not be counted as a continuous
    multi-dimensional block; only blocks with pr_out above the threshold are classified."""
    g = torch.Generator().manual_seed(0)
    n = 6000
    noisy_line = torch.stack([torch.randn(n, generator=g), 0.04 * torch.randn(n, generator=g)], 1)
    which = torch.rand(n, generator=g) < 0.5
    two_lines = torch.zeros(n, 2)
    two_lines[which, 0] = torch.randn(int(which.sum()), generator=g)
    two_lines[~which, 1] = torch.randn(int((~which).sum()), generator=g)
    r = _many_blocks([noisy_line, _circle(n), two_lines, _circle(40)])    # the last: too few samples
    assert r["pr_out"][0] < 1.01 and abs(float(r["line_index"][0])) < 0.1   # the trap: looks "continuous"
    assert r["line_dim"][0] == pytest.approx(2.0, abs=0.05)                 # whitened dimension, per block
    assert r["line_dim"][1] == pytest.approx(2.0, abs=0.05) and torch.isnan(r["line_dim"][3])
    s = summarize_units(r)
    sh = s["shares"]
    assert sh["n_enough"] == 3 and sh["n_multi_dim"] == 2 and sh["threshold"] == 1.5
    assert sh["frac_multi_dim"] == pytest.approx(2 / 3)                    # circle and two lines
    assert sh["frac_continuous"] == pytest.approx(1 / 3)                   # the circle only
    assert sh["frac_bundled"] == pytest.approx(1 / 3)                      # the two lines only
    # line statistics: over the multi-dimensional blocks only; the others keep every block
    assert s["line_index"]["n_used"] == 2 and s["line_dim"]["n_used"] == 2
    assert s["line_index"]["q50"] == pytest.approx(0.5, abs=0.06)          # median of about 0 and 1
    assert s["pr_out"]["n_used"] == 3 and s["pr_out"]["n_units"] == 4
    # each kind alone
    one = lambda z: summarize_units(_many_blocks([z]))["shares"]
    assert (one(noisy_line)["frac_multi_dim"], one(noisy_line)["frac_continuous"],
            one(noisy_line)["frac_bundled"]) == (0.0, 0.0, 0.0)
    assert (one(_circle(n))["frac_continuous"], one(_circle(n))["frac_bundled"]) == (1.0, 0.0)
    assert (one(two_lines)["frac_continuous"], one(two_lines)["frac_bundled"]) == (0.0, 1.0)
    # two lines at cosine 0.99: line index 1 but pr_out about 1.01, so not "bundled" either
    u = _orthonormal(2)
    near = torch.stack([u[0], (0.99 * u[0] + math.sqrt(1 - 0.99 ** 2) * u[1])]).unsqueeze(0)
    L = gram_sqrt(near)
    m, lm = Moments(1, 2), LineMoments(1, 2)
    m.update(torch.zeros(n, dtype=torch.long), two_lines, L)
    lm.update(torch.zeros(n, dtype=torch.long), two_lines, whitener(m, L))
    rn = effective_dims(m, L, 100, lm)
    assert rn["pr_out"][0] < 1.05 and rn["line_index"][0] > 0.9
    assert summarize_units(rn)["shares"]["frac_bundled"] == 0.0
    # the threshold is a parameter; with nothing above it there is no line statistic
    assert summarize_units(r, threshold=1.0)["shares"]["frac_continuous"] == pytest.approx(2 / 3)
    hi = summarize_units(r, threshold=2.5)
    assert hi["shares"]["frac_multi_dim"] == 0.0 and hi["line_index"]["n_used"] == 0
    empty = summarize_units(_many_blocks([_circle(40)]))["shares"]
    assert empty["n_enough"] == 0 and empty["frac_multi_dim"] is None


def test_line_index_separates_dense_from_sparse_codes_not_manifolds():
    """A limit, written down as a test so that nobody reads the controls as a finding.

    The data here has ONLY one-dimensional features (a sparse superposition; no manifold).
    A BSF still reads as "continuous" (trained or NOT trained), and the two pseudo-block
    controls read as "bundled": a block's code is a dense linear read-out, a pseudo-block of
    S=1 TopK units has exact zeros in the members that did not fire. So the gap between a
    BSF and these controls is there by construction and says nothing about manifolds."""
    from types import SimpleNamespace
    from bsf_text.bsf_train import LayerTrainer, norm_stats
    d, K, S = 32, 256, 4
    g = torch.Generator().manual_seed(1)
    feats = torch.nn.functional.normalize(torch.randn(K, d, generator=g), dim=1)
    p = 1.0 / torch.arange(1, K + 1).float() ** 0.7
    p = p / p.sum() * 6.0                                        # about 6 features per token

    def sample(n):
        on = torch.rand(n, K, generator=g) < p
        return (torch.exp(0.3 * torch.randn(n, K, generator=g)) * on) @ feats \
            + 0.05 * torch.randn(n, d, generator=g)
    Xtr, Xte = sample(20000), sample(8000)
    mu, s = norm_stats(Xtr)

    def make(G, S_, l0, steps):
        torch.manual_seed(0)
        b = SimpleNamespace(variant="vanilla", n_groups=G, group_size=S_, l0=l0)
        t = SimpleNamespace(lr=3e-3, warmup=0.05, snr=0.0, dead_window_tokens=10 ** 9)
        tr = LayerTrainer(0, b, t, d, total_steps=max(steps, 1), device="cpu")
        tr.set_norm(mu, s)
        for _ in range(steps):
            tr.train_step(Xtr[torch.randint(0, len(Xtr), (256,))])
        return BSFFeaturizer(BSFCodec(tr.model, mu, s, "vanilla", "cpu", 0), f"G{G}S{S_}n{steps}")
    trained, sae = make(K // S, S, 2, 300), make(K, 1, 8, 300)
    trained.name = "trained"
    res = analyse_layer([trained], Xte, sae, control_top=128, min_count=100, seed=0, chunk=4000)
    share = {k: summarize_units(v)["shares"] for k, v in res.items()}
    assert set(share) == {"trained", "untrained_trained"} | {
        f"{how}_{kind}_S{S}" for how in ("random", "coactive") for kind in ("sparse", "dense")}
    for name in ("trained", "untrained_trained"):                # no manifold, yet "continuous"
        assert share[name]["frac_continuous"] > 0.8 and share[name]["frac_bundled"] == 0.0, share
    for name in (f"random_sparse_S{S}", f"coactive_sparse_S{S}"):   # these cannot read as continuous
        assert share[name]["frac_continuous"] == 0.0 and share[name]["frac_multi_dim"] > 0.8, share
        assert share[name]["frac_bundled"] > 0.4, share
    for name in (f"random_dense_S{S}", f"coactive_dense_S{S}"):  # like for like: continuous too
        assert share[name]["frac_continuous"] > 0.8 and share[name]["frac_bundled"] == 0.0, share
    # the presence statistic does not call any of this a planted feature
    for name, sh in share.items():
        assert sh["frac_present_continuous"] <= 0.15, (name, sh)


@pytest.mark.parametrize("sigma,lo,hi", [(0.0, 0.95, 1.05), (0.2, 0.35, 0.6), (0.3, 0.1, 0.35)])
def test_line_index_drops_with_dense_interference(sigma, lo, hi):
    """Two orthogonal lines, each token on one of them, plus Gaussian interference on both
    coordinates (what a block's linear encoder gives on a token of the OTHER feature).
    Exact zeros give line index 1; interference of 0.2 / 0.3 of the amplitude gives about
    0.48 / 0.22, while pr_out stays 2. The numbers quoted in block_rank.py."""
    g = torch.Generator().manual_seed(0)
    n = 40000
    k = torch.randint(0, 2, (n,), generator=g)
    a = torch.randn(n, generator=g).sign() * torch.exp(0.3 * torch.randn(n, generator=g))
    z = torch.zeros(n, 2)
    z[torch.arange(n), k] = a
    r = _one_block(z + sigma * torch.randn(n, 2, generator=g), _orthonormal(2))
    assert lo < r["line_index"] < hi and r["pr_out"] == pytest.approx(2.0, abs=0.05)
