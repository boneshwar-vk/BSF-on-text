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

batch_frac F (default 1.0) lowers the memory of the aux term on a small card. The aux
term is then computed on the first ceil(F * N) rows of the batch only: the same formula
on that sub-batch (its residual, its top-k among the candidate blocks, its normaliser).
The rows of a batch are already shuffled, so this is an unbiased estimate of the same
loss with more noise. The main reconstruction loss and the fired mask always use the
whole batch. With F = 1.0 nothing is sliced: the code path is the one without the option.

Memory with F < 1 does NOT fall to zero with F. Two tensors do not depend on F: the
gradient of the sub-batch codes is written back into a tensor of the whole batch (one
code tensor, [N, G, S]), and the gradient of the decoder from the aux term is a second
decoder-sized tensor. With F < 1 the aux reconstruction therefore makes no copy of the
dead blocks' codes and atoms at all (the F = 1 path gathers both, and the backward of a
gather allocates a tensor of the full size again): the sub-batch codes are multiplied by
a mask over all blocks, zero outside the chosen dead blocks. That is the same e_hat as
the F = 1 formula on the sub-batch. The price is time: one decoder product on F of the
batch on every step that has a dead block, however few are dead. bsf_text/memory.py
models the memory that remains; tests/test_memory_model.py counts it.
"""
from __future__ import annotations

import math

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
    frac = _get(ax, "batch_frac")
    frac = 1.0 if frac is None else float(frac)
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"auxk.batch_frac must be in (0, 1], got {frac!r}")
    return {"enabled": bool(_get(ax, "enabled", False)), "k": int(k),
            "alpha": float(1.0 / (l0 * S) if alpha is None else alpha), "select": select,
            "batch_frac": frac}


def aux_rows(n: int, batch_frac: float) -> int:
    """Rows of a batch of n that the aux term uses: ceil(batch_frac * n), at least 1."""
    return n if batch_frac >= 1.0 else max(1, min(n, math.ceil(batch_frac * n)))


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


def topk_loss(model, x, target=None, dead=None, k_aux: int = 0, select: str = "dead",
              batch_frac: float = 1.0):
    """One forward for the main loss, the aux loss and the fired mask.

    Returns (recon, aux, fired [G] bool, n_aux). `fired` comes from the codes, not
    from the TopK mask: a selected relu_topk unit can be exactly 0. `aux` is a
    constant zero (no graph) when no block qualifies or when it is not finite.
    With k_aux=0, `recon` and its gradients equal `model.loss(x, target)`.
    batch_frac < 1: the aux term uses the first ceil(batch_frac * N) rows only (see the
    module docstring); recon and fired use all N.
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
    nb = aux_rows(len(a), batch_frac)
    if nb < len(a):                    # the aux term on a sub-batch: views, nothing is copied
        a, n, m, e = a[:nb], n[:nb], m[:nb], e[:nb]
    if select == "dead":
        if dead is None:
            return recon, aux, fired, n_aux
        # Only the dead blocks can be chosen. With F = 1 only their columns are touched, so
        # the time grows with the number of dead blocks, not with the dictionary size. The
        # memory does not follow that line: see bsf_text/memory.py and the README.
        di = dead.nonzero().flatten()
        k = min(int(k_aux), len(di))
        if k <= 0:
            return recon, aux, fired, n_aux
        m_aux = group_topk(n.detach()[:, di], k)
        if nb == len(x_hat):               # F = 1: the code path without the option
            a_c = a[:, di]
            atoms_c = atoms.reshape(G, S, -1)[di].reshape(len(di) * S, -1)
        else:                              # F < 1: a mask over all blocks, no gather
            full = m_aux.new_zeros(nb, G)
            full[:, di] = m_aux
            a_c, m_aux, atoms_c = a, full, atoms
            del full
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
