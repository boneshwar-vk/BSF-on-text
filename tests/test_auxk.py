"""AuxK maths on tiny random models (CPU). See src/bsf_text/auxk.py for the formulae."""
from types import SimpleNamespace

import pytest
import torch

from bsf_text.auxk import auxk_options, candidates, topk_loss
from bsf_text.bsf import build_bsf
from bsf_text._vendor.bsf.base import group_topk

D, G, L0 = 16, 12, 3


def _model(variant, S, seed=0):
    torch.manual_seed(seed)
    m, _ = build_bsf(variant, D, G, S, L0)
    with torch.no_grad():
        for prm in m.parameters():
            prm.add_(0.05 * torch.randn_like(prm))
        m.normalize_decoder()
    return m


def _x(n=64, seed=1):
    return torch.randn(n, D, generator=torch.Generator().manual_seed(seed))


def _grads(m):
    return {k: (None if p.grad is None else p.grad.clone()) for k, p in m.named_parameters()}


def _kill(m, blocks, S):
    """Make `blocks` dead: their encoder output is ~0, so they never enter the TopK."""
    cols = torch.tensor([g * S + s for g in blocks for s in range(S)])
    with torch.no_grad():
        m.W_enc[:, cols] *= 1e-4
        m.b_enc[cols] = 0.0
    return cols


CASES = [("vanilla", 1), ("vanilla", 2), ("grassmannian", 1), ("grassmannian", 2), ("relu_topk", 1)]


@pytest.mark.parametrize("variant,S", CASES)
def test_topk_loss_equals_vendored(variant, S):
    m = _model(variant, S)
    x, tgt = _x(), _x(seed=2)
    ref, _ = m.loss(x, target=tgt)
    ref.backward()
    g_ref = _grads(m)
    m.zero_grad()
    recon, aux, fired, n_aux = topk_loss(m, x, tgt, k_aux=0)
    recon.backward()
    assert recon.item() == pytest.approx(ref.item(), abs=1e-6)
    assert aux.item() == 0.0 and n_aux == 0 and fired.shape == (G,)
    for k, g in _grads(m).items():
        assert torch.allclose(g, g_ref[k], atol=1e-6), k
    with torch.no_grad():
        assert torch.equal(fired, (m.encode(x).norm(dim=-1) > 0).any(0))


def test_dead_block_gets_no_recon_gradient():
    S = 2
    m = _model("vanilla", S)
    cols = _kill(m, [4], S)
    recon, _, fired, _ = topk_loss(m, _x())
    recon.backward()
    assert not fired[4]
    assert (m.W_enc.grad[:, cols] == 0).all() and (m.b_enc.grad[cols] == 0).all()
    assert (m.W_dec.grad[cols] == 0).all()
    assert m.W_enc.grad.abs().sum() > 0


@pytest.mark.parametrize("S", [1, 2])
def test_auxk_gradient_reaches_dead_block(S):
    m = _model("vanilla", S)
    cols = _kill(m, [4, 7], S)
    dead = torch.zeros(G, dtype=torch.bool)
    dead[[4, 7]] = True
    recon, aux, fired, n_aux = topk_loss(m, _x(), dead=dead, k_aux=8, select="dead")
    assert n_aux == 2 and aux.item() > 0
    aux.backward()
    assert m.W_enc.grad[:, cols].abs().sum() > 0 and m.b_enc.grad[cols].abs().sum() > 0
    assert m.W_dec.grad[cols].abs().sum() > 0
    live = torch.tensor([s for s in range(S)])                  # block 0 is alive
    assert (m.W_enc.grad[:, live] == 0).all() and (m.b_enc.grad[live] == 0).all()
    assert (m.W_dec.grad[live] == 0).all()


def test_auxk_gradient_grassmannian():
    m = _model("grassmannian", 2)
    with torch.no_grad():
        m.gamma[[4, 7]] = 1e-4
    dead = torch.zeros(G, dtype=torch.bool)
    dead[[4, 7]] = True
    recon, aux, fired, n_aux = topk_loss(m, _x(), dead=dead, k_aux=8)
    assert not fired[4] and not fired[7] and n_aux == 2
    aux.backward()
    assert m.B_raw.grad[[4, 7]].abs().sum() > 0 and (m.gamma.grad[[4, 7]] != 0).all()
    assert (m.B_raw.grad[0] == 0).all() and m.gamma.grad[0] == 0


def test_auxk_zero_when_nothing_dead():
    m = _model("vanilla", 2)
    x = _x()
    recon, aux, _, n_aux = topk_loss(m, x, dead=torch.zeros(G, dtype=torch.bool), k_aux=8)
    assert aux.item() == 0.0 and n_aux == 0 and not aux.requires_grad
    (recon + 0.5 * aux).backward()
    g = _grads(m)
    m.zero_grad()
    m.loss(x)[0].backward()
    for k, v in _grads(m).items():
        assert torch.allclose(g[k], v, atol=1e-6), k


def test_auxk_k_clipped_to_dead_count():
    m = _model("vanilla", 2)
    dead = torch.zeros(G, dtype=torch.bool)
    dead[[1, 9]] = True
    assert topk_loss(m, _x(), dead=dead, k_aux=8)[3] == 2
    assert topk_loss(m, _x(), dead=dead, k_aux=1)[3] == 1


def test_auxk_nonfinite_is_zero():
    m = _model("vanilla", 2)
    x = _x()
    with torch.no_grad():
        tgt = m(x)[0]                                           # residual is exactly zero
    dead = torch.zeros(G, dtype=torch.bool)
    dead[[1, 9]] = True
    recon, aux, _, n_aux = topk_loss(m, x, tgt, dead=dead, k_aux=8)
    assert recon.item() == 0.0 and aux.item() == 0.0 and n_aux == 0
    (recon + aux).backward()
    assert all(torch.isfinite(g).all() for g in _grads(m).values())


def test_auxk_normalisation():
    S = 2
    m = _model("vanilla", S)
    cols = _kill(m, [4], S)
    with torch.no_grad():
        m.W_enc[:, cols] = 0.0                                  # the aux reconstruction is exactly 0
    x = _x()
    dead = torch.zeros(G, dtype=torch.bool)
    dead[4] = True
    recon, aux, _, n_aux = topk_loss(m, x, dead=dead, k_aux=4)
    with torch.no_grad():
        e = x - m(x)[0]
        want = e.pow(2).mean() / (e - e.mean(0)).pow(2).mean()
    assert n_aux == 1 and aux.item() == pytest.approx(want.item(), rel=1e-5)
    assert aux.item() >= 1.0                                    # predicting 0 is no better than the mean


def test_runner_up_selects_ranks_l0_to_2l0():
    S = 2
    m = _model("vanilla", S)
    x = _x()
    recon, aux, _, n_aux = topk_loss(m, x, k_aux=L0, select="runner_up")
    assert n_aux == L0
    with torch.no_grad():
        a, atoms, _ = candidates(m, x)
        n = a.norm(dim=-1)
        m_aux = group_topk(n, 2 * L0) - group_topk(n, L0)       # ranks l0+1 .. 2*l0
        assert (m_aux.sum(1) == L0).all()
        e = x - m(x)[0]
        e_hat = (a * m_aux.unsqueeze(-1)).flatten(1) @ atoms
        want = (e_hat - e).pow(2).mean() / (e - e.mean(0)).pow(2).mean()
    assert aux.item() == pytest.approx(want.item(), rel=1e-5)
    # clipped to the blocks that exist outside the TopK
    assert topk_loss(m, x, k_aux=100, select="runner_up")[3] == G - L0


def test_fired_from_codes_not_mask():
    torch.manual_seed(0)
    m, _ = build_bsf("relu_topk", D, G, 1, L0)
    with torch.no_grad():
        m.b_enc.fill_(-50.0)
        m.b_enc[[2, 5]] = 50.0                                  # only two units can be positive
    _, _, fired, _ = topk_loss(m, _x())
    assert fired.nonzero().flatten().tolist() == [2, 5]         # the TopK mask has 3 per row


def test_auxk_options_defaults():
    t = SimpleNamespace()
    o = auxk_options(SimpleNamespace(l0=8, group_size=4), t)
    assert o == {"enabled": False, "k": 128, "alpha": 1 / 32, "select": "dead", "batch_frac": 1.0}
    o = auxk_options(SimpleNamespace(l0=32, group_size=1), t)
    assert o["k"] == 512 and o["alpha"] == 1 / 32              # Gao et al.: 1/k, 512 latents
    # one over the ACTIVE COORDINATES: the same weight for every block size at 32 coordinates
    for S, l0 in ((1, 32), (2, 16), (4, 8), (8, 4)):
        o = auxk_options(SimpleNamespace(l0=l0, group_size=S), t)
        assert o["alpha"] == 1 / 32 and o["k"] * S == 512
    assert auxk_options(SimpleNamespace(l0=11, group_size=3), t)["alpha"] == pytest.approx(1 / 33)
    t = SimpleNamespace(auxk=SimpleNamespace(enabled=True, k=None, alpha=None, select="runner_up"))
    o = auxk_options(SimpleNamespace(l0=8, group_size=4), t)
    assert o == {"enabled": True, "k": 8, "alpha": 1 / 32, "select": "runner_up", "batch_frac": 1.0}
    t = SimpleNamespace(auxk={"enabled": True, "k": 7, "alpha": 0.5, "select": "dead"})
    assert auxk_options(SimpleNamespace(l0=8, group_size=4), t)["k"] == 7
    with pytest.raises(ValueError):
        auxk_options(SimpleNamespace(l0=8, group_size=4),
                     SimpleNamespace(auxk=SimpleNamespace(select="nope")))


def test_candidates_reject_group_lasso():
    m, _ = build_bsf("group_lasso", D, G, 2, L0)
    with pytest.raises(TypeError):
        candidates(m, _x())
