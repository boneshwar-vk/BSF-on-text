"""Auxiliary dead-block loss (AuxK) for the TopK variants.

Without it, a block that never enters the TopK gets a reconstruction gradient of
exactly zero and can never come back. AuxK lets a second set of blocks reconstruct
the main residual, so those blocks receive a gradient.

    a, atoms, bias = candidates(model, x)            a [N, G, S] un-gated codes
    n     = ||a_g||                                   [N, G]
    m     = top-l0 mask of n                          (vendored group_topk)
    z     = a * m ;  x_hat = z.flatten @ atoms (+ bias)
    recon = mean((target - x_hat)^2)                  = the vendored loss
    e     = (target - x_hat).detach()
    m_aux = top-k mask of n among the candidate blocks
    e_hat = (a * m_aux).flatten @ atoms               no bias
    aux   = mean((e_hat - e)^2) / mean((e - mean_batch(e))^2)
    total = recon + alpha * aux

alpha defaults to 1 / (l0 * S), one over the number of ACTIVE COORDINATES. With S = 1
this is Gao et al.'s 1/k (1/32 at l0 = 32). The BSF paper writes 1/l with l in blocks,
which would give a block featurizer a larger aux weight than the scalar baseline it is
compared with (1/8 at S = 4 against 1/32 at S = 1, same 32 active coordinates). The run
plan passes --auxk-alpha 0.03125 to every arm; --auxk-alpha selects any other value.

Two candidate rules:
  dead       blocks that have not fired for `dead_window_tokens` (Gao et al. 2024)
  runner_up  the blocks ranked l0+1 .. l0+k, dead or not (the BSF paper's description)
"""
from __future__ import annotations

import torch
from einops import rearrange

from ._vendor.bsf import GrassmannianBSF, VanillaBSF
from ._vendor.bsf.base import group_topk
from .topk_sae import ReLUTopKSAE

SELECT = ("dead", "runner_up")


def _get(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def auxk_options(bcfg, tcfg) -> dict:
    """Resolved AuxK settings. k is a number of BLOCKS.

    Defaults: off; select "dead"; alpha 1 / (l0 * S), i.e. one over the active
    coordinates, the same for every block size at a fixed coordinate budget; k =
    max(l0, 512 // S) for "dead" (512 coordinates, rounded down to whole blocks), l0 for
    "runner_up".
    """
    ax = getattr(tcfg, "auxk", None)
    l0, S = int(bcfg.l0), int(bcfg.group_size)
    select = str(_get(ax, "select") or "dead")
    if select not in SELECT:
        raise ValueError(f"auxk.select must be one of {SELECT}, got {select!r}")
    k, alpha = _get(ax, "k"), _get(ax, "alpha")
    if k is None:
        k = max(l0, 512 // S) if select == "dead" else l0
    return {"enabled": bool(_get(ax, "enabled", False)), "k": int(k),
            "alpha": float(1.0 / (l0 * S) if alpha is None else alpha), "select": select}


def candidates(model, x):
    """(a [N, G, S] un-gated codes, atoms [G*S, d], decoder bias [d] or None)."""
    G, S = model.n_groups, model.group_size
    if isinstance(model, ReLUTopKSAE):
        return model.preact(x), model.W_dec, model.b_dec
    if isinstance(model, VanillaBSF):
        a = rearrange(x @ model.W_enc + model.b_enc, 'n (g s) -> n g s', g=G, s=S)
        return a, model.W_dec, None
    if isinstance(model, GrassmannianBSF):
        atoms = model.decoder_atoms()                    # one QR, reused for encode and decode
        a = rearrange(x @ atoms.t(), 'n (g s) -> n g s', g=G, s=S)
        return a * model.gamma[None, :, None], atoms, None
    raise TypeError(f"AuxK / exact dead tracking needs a TopK variant, got {type(model).__name__}")


def topk_loss(model, x, target=None, dead=None, k_aux: int = 0, select: str = "dead"):
    """One forward for the main loss, the aux loss and the fired mask.

    Returns (recon, aux, fired [G] bool, n_aux). `fired` comes from the codes, not
    from the TopK mask: a selected relu_topk unit can be exactly 0. `aux` is a
    constant zero (no graph) when no block qualifies or when it is not finite.
    With k_aux=0, `recon` and its gradients equal `model.loss(x, target)`.
    """
    target = x if target is None else target
    a, atoms, bias = candidates(model, x)
    n = a.norm(dim=-1)
    m = group_topk(n, model.l0)
    z = a * m.unsqueeze(-1)
    x_hat = z.flatten(1) @ atoms
    if bias is not None:
        x_hat = x_hat + bias
    recon = (target - x_hat).pow(2).mean()
    fired = (z.detach().norm(dim=-1) > 0).any(0)
    aux, n_aux = recon.new_zeros(()), 0
    if k_aux <= 0:
        return recon, aux, fired, n_aux
    G, S = model.n_groups, model.group_size
    e = (target - x_hat).detach()
    if select == "dead":
        if dead is None:
            return recon, aux, fired, n_aux
        # Only the dead blocks can be chosen, so only their columns are touched: the cost
        # is proportional to the number of dead blocks, not to the dictionary size.
        di = dead.nonzero().flatten()
        k = min(int(k_aux), len(di))
        if k <= 0:
            return recon, aux, fired, n_aux
        a_c = a[:, di]
        m_aux = group_topk(n.detach()[:, di], k)
        atoms_c = atoms.reshape(G, S, -1)[di].reshape(len(di) * S, -1)
    elif select == "runner_up":
        k = min(int(k_aux), G - model.l0)
        if k <= 0:
            return recon, aux, fired, n_aux
        score = n.detach().clone()
        score[m.bool()] = -1.0                              # exclude the l0 selected blocks
        a_c, m_aux, atoms_c = a, group_topk(score, k), atoms
        del score
    else:
        raise ValueError(f"select must be one of {SELECT}, got {select!r}")
    e_hat = (a_c * m_aux.unsqueeze(-1)).flatten(1) @ atoms_c
    val = (e_hat - e).pow(2).mean() / (e - e.mean(0)).pow(2).mean()
    if bool(torch.isfinite(val)):
        aux, n_aux = val, k
    return recon, aux, fired, n_aux
