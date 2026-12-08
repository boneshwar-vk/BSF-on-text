"""How many dimensions does a block really use?

A block has S coordinates, but it may write along one direction only. For block g with
atoms D_g [S, d] and the tokens t on which it is active (code z_t, norm > 0):

    L_g = (D_g D_g^T)^(1/2)            so v_t = z_t L_g has ||v_t|| = ||z_t D_g||
    M_g = mean_t v_t^T v_t = L_g C_g L_g          C_g = code second moment (not centred)

Effective dimensions from the eigenvalues lam of M_g (the OUTPUT metric, basis free):
    pr_out = (sum lam)^2 / sum lam^2              participation ratio
    sr_out = sum lam / max lam                    stable rank
    pr_code            the same on C_g (basis dependent; shown for contrast)
    pr_out_centered    the same on M_g - vbar^T vbar
    dir_dim            1 / E[(u.u')^2] over distinct pairs, u_t = v_t / ||v_t||

A participation ratio of 2 does not tell "one 2-D manifold" from "two unrelated 1-D
features in one block". The line index does. It is computed on WHITENED outputs:

    w_t = v_t M_g^(-1/2)       pseudo-inverse on the eigen-directions with
                               lam > floor * max lam (default floor 1e-3)
    q_t = w_t / ||w_t||
    c2 = E[(q.q')^2], c4 = E[(q.q')^4] over distinct pairs (unbiased, from 2nd/4th moments)
    D = 1 / c2,   kappa = c4 / c2^2
    uniform sphere of dimension D: kappa = 3D/(D+2);  D orthogonal lines: kappa = D
    line_index = (kappa - 3D/(D+2)) / (D - 3D/(D+2)),  defined for D > 1.05

0 = a continuous set of directions, 1 = separate lines. Whitening is what makes this
hold for lines that are NOT orthogonal: it maps any set of S independent lines to
orthogonal ones and any Gaussian cloud to an isotropic one. Without it, two features
that never fire together but whose atoms have cosine 0.5 would read as "continuous".
Whitening needs M_g, so the data is read twice (`accumulate`).

Limit of the floor: a direction that carries less than `floor` of the top eigenvalue
is treated as unused. A block with one such direction has D = 1 and no line index.

The line index says nothing about HOW MUCH variance a direction carries: whitening
removes that on purpose. One feature plus 4% noise across it (pr_out 1.003) has line
index 0, like a circle; two lines at cosine 0.99 (pr_out 1.01) have line index 1. So the
index is only read for blocks that are multi-dimensional in the first place:

    multi-dimensional   pr_out > threshold                       (default 1.5)
    continuous          multi-dimensional and line_index < 0.2
    bundled             multi-dimensional and line_index > 0.8

`summarize_units` reports line_index (and line_dim = D, the whitened dimension) over the
multi-dimensional blocks only, and the three shares among the blocks with enough
samples. The per-block arrays keep every value.

Controls built from an S=1 featurizer: `random` groups of alive units and `coactive`
groups (greedy Jaccard on co-firing). A pseudo-block is active when any member fires.

Presence (needs the un-gated read-out of a block, `Featurizer.preact`): of the tokens on
which the block's un-gated output norm is at least half its RMS norm over active tokens,
the share on which the block is on. Near 1: the block is on whenever it reads something
strong (a feature that is present or absent). Low: the block is on only for the top of a
continuous range of read-outs, or it keeps losing the TopK. A block that is
multi-dimensional, continuous AND present/absent is what one planted circle looks like
(`frac_present_continuous`); scripts/16_toy_calibration.py says when that reading is right.

Like-for-like controls (`analyse_layer`): `untrained_<name>` (same shape and
initialisation, not trained) and `random_dense_S<S>` / `coactive_dense_S<S>` (pseudo-blocks
with the un-gated codes of their members). `random_sparse_S<S>` / `coactive_sparse_S<S>`
keep the gated codes.

LIMIT of the comparison with the SPARSE controls. The line index tells lines from a continuous
set only when the code is EXACTLY zero off the line. A pseudo-block of S=1 TopK units has
that by construction (a member that did not fire is 0), so the controls read "bundled"
whatever the data. A real block's code is a dense linear read-out: on a token of feature
A the coordinates of a bundled feature B hold interference, not zeros, and whitening
enlarges it when B is rarer. Two orthogonal lines with interference of 0.2 / 0.3 of the
amplitude have line index 0.48 / 0.22; on data with one-dimensional features only, a BSF
(trained or untrained) reads "continuous" for most blocks. So `frac_continuous` of a BSF
against these controls is not evidence of multi-dimensional features
(tests/test_block_rank.py, test_line_index_separates_dense_from_sparse_codes_not_manifolds).
"""
from __future__ import annotations

import numpy as np
import torch

from .featurizers import Featurizer

STATS = ("pr_out", "sr_out", "pr_code", "pr_out_centered", "dir_dim", "line_index", "line_dim",
         "presence")
LINE_STATS = ("line_index", "line_dim")           # summarised over multi-dimensional blocks only
SHARES = ("frac_multi_dim", "frac_continuous", "frac_bundled", "frac_present_continuous")
WHITEN_FLOOR = 1e-3
MULTI_DIM_THRESHOLD = 1.5
LINE_CONTINUOUS, LINE_BUNDLED = 0.2, 0.8
PRESENCE_RADIUS = 0.5          # "strong read-out": at least this share of the block's RMS active norm
PRESENCE_MIN = 0.5             # a block is "present/absent" above this presence


def gram_sqrt(W_units: torch.Tensor) -> torch.Tensor:
    """[G, S, d] -> L [G, S, S] symmetric with L @ L = D_g D_g^T (identity for orthonormal atoms)."""
    gram = torch.einsum("gsd,gtd->gst", W_units.double(), W_units.double())
    lam, Q = torch.linalg.eigh(gram)
    return (Q * lam.clamp_min(0).sqrt().unsqueeze(-2)) @ Q.transpose(-1, -2)


class Moments:
    """First pass: streaming moments of the active codes of every unit."""

    def __init__(self, n_units: int, S: int, device="cpu"):
        self.G, self.S = int(n_units), int(S)
        self.n = torch.zeros(n_units, dtype=torch.float64, device=device)
        self.s1 = torch.zeros(n_units, S, dtype=torch.float64, device=device)
        self.s2 = torch.zeros(n_units, S, S, dtype=torch.float64, device=device)   # code space
        self.u2 = torch.zeros(n_units, S, S, dtype=torch.float64, device=device)   # output directions

    def update(self, unit_idx: torch.Tensor, z: torch.Tensor, L: torch.Tensor) -> None:
        """unit_idx [M] (which unit each row belongs to), z [M, S] active codes, L [G, S, S]."""
        if len(unit_idx) == 0:
            return
        unit_idx = unit_idx.to(self.n.device)
        z = z.to(self.n.device).double()
        self.n.index_add_(0, unit_idx, torch.ones(len(z), dtype=torch.float64, device=z.device))
        self.s1.index_add_(0, unit_idx, z)
        self.s2.index_add_(0, unit_idx, z.unsqueeze(2) * z.unsqueeze(1))
        v = torch.einsum("ms,mst->mt", z, L.to(z)[unit_idx])
        u = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        self.u2.index_add_(0, unit_idx, u.unsqueeze(2) * u.unsqueeze(1))


def whitener(m: Moments, L: torch.Tensor, floor: float = WHITEN_FLOOR) -> torch.Tensor:
    """T [G, S, S] with w = z @ T_g = v M_g^(-1/2) in the eigenbasis of M_g.

    Eigen-directions with lam <= floor * max lam are dropped (their column of T is 0), so
    noise in an unused direction is not blown up to unit variance. Units that never fired
    get T = 0.
    """
    L = L.to(m.s2)
    M = L @ (m.s2 / m.n.clamp_min(1)[:, None, None]) @ L
    lam, Q = torch.linalg.eigh(M)
    keep = lam > floor * lam.max(-1, keepdim=True).values.clamp_min(1e-300)
    scale = torch.where(keep, lam.clamp_min(1e-300).rsqrt(), torch.zeros_like(lam))
    return L @ (Q * scale.unsqueeze(-2))


class LineMoments:
    """Second pass: 2nd and 4th moments of the whitened, normalised outputs."""

    def __init__(self, n_units: int, S: int, device="cpu"):
        self.n = torch.zeros(n_units, dtype=torch.float64, device=device)
        self.q2 = torch.zeros(n_units, S, S, dtype=torch.float64, device=device)
        self.q4 = torch.zeros(n_units, S * S, S * S, dtype=torch.float32, device=device)
        self.big = torch.zeros(n_units, dtype=torch.float64, device=device)      # strong read-outs
        self.big_on = torch.zeros(n_units, dtype=torch.float64, device=device)   # ... with the unit on

    def update_presence(self, a: torch.Tensor, on: torch.Tensor, L: torch.Tensor,
                        rms: torch.Tensor) -> None:
        """a [n, G, S] un-gated codes of EVERY unit on n tokens, on [n, G] which units are on,
        rms [G] RMS output norm of each unit over its active tokens."""
        r = torch.einsum("ngs,gst->ngt", a.to(self.big.device).float(), L.float()).norm(dim=-1)
        strong = r >= PRESENCE_RADIUS * rms.float().clamp_min(1e-30)
        self.big += strong.sum(0)
        self.big_on += (strong & on.to(strong.device)).sum(0)

    def update(self, unit_idx: torch.Tensor, z: torch.Tensor, T: torch.Tensor) -> None:
        """unit_idx [M], z [M, S] active codes, T [G, S, S] from `whitener`."""
        if len(unit_idx) == 0:
            return
        unit_idx = unit_idx.to(self.n.device)
        w = torch.einsum("ms,mst->mt", z.to(self.n.device).double(), T.to(self.q2)[unit_idx])
        q = w / w.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        qq = q.unsqueeze(2) * q.unsqueeze(1)
        self.n.index_add_(0, unit_idx, torch.ones(len(q), dtype=torch.float64, device=q.device))
        self.q2.index_add_(0, unit_idx, qq)
        f = qq.reshape(len(q), -1).float()
        self.q4.index_add_(0, unit_idx, f.unsqueeze(2) * f.unsqueeze(1))


def _pr_sr(M: torch.Tensor):
    lam = torch.linalg.eigvalsh(M).clamp_min(0)
    tot = lam.sum(-1)
    return tot.pow(2) / lam.pow(2).sum(-1), tot / lam.max(-1).values


def _pair_moment(S2: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """Unbiased E[(a.a')^2] over distinct pairs from the mean outer product A = S2 / n:
    (n ||A||_F^2 - 1) / (n - 1), for unit vectors a."""
    A = S2.double() / n[:, None, None]
    return (n * A.pow(2).sum((-1, -2)) - 1) / (n - 1).clamp_min(1)


def effective_dims(m: Moments, L: torch.Tensor, min_count: int = 100,
                   line: LineMoments | None = None) -> dict:
    """Per unit: n and the statistics in STATS. nan where n < min_count. `line_index`
    needs the second pass (`line`); without it, it is nan."""
    n = m.n.clamp_min(1)
    L = L.to(m.s2)
    C = m.s2 / n[:, None, None]
    M = L @ C @ L
    vbar = torch.einsum("gs,gst->gt", m.s1 / n[:, None], L)
    out = {"n": m.n.clone()}
    out["pr_out"], out["sr_out"] = _pr_sr(M)
    out["pr_code"], _ = _pr_sr(C)
    out["pr_out_centered"], _ = _pr_sr(M - vbar.unsqueeze(2) * vbar.unsqueeze(1))
    out["dir_dim"] = 1.0 / _pair_moment(m.u2, n)
    nan = torch.full_like(out["dir_dim"], float("nan"))
    if line is not None:
        c2, c4 = _pair_moment(line.q2, n), _pair_moment(line.q4, n)
        D = 1.0 / c2                                   # number of whitened directions in use
        sphere = 3 * D / (D + 2)
        out["line_index"] = torch.where(D > 1.05, (c4 / c2.pow(2) - sphere) / (D - sphere), nan)
        out["line_dim"] = D
        out["presence"] = torch.where(line.big > 0, line.big_on / line.big.clamp_min(1), nan)
    else:
        out["line_index"], out["line_dim"], out["presence"] = nan.clone(), nan.clone(), nan.clone()
    bad = m.n < min_count
    for k in STATS:
        out[k] = torch.where(bad, nan, out[k])
    return out


def _active(feat: Featurizer, x: torch.Tensor):
    z = feat.encode(x.float())
    idx = (z.norm(dim=-1) > 0).nonzero(as_tuple=False)
    return idx[:, 1], z[idx[:, 0], idx[:, 1]]


@torch.no_grad()
def accumulate(feat: Featurizer, acts: torch.Tensor, chunk: int = 1024, L: torch.Tensor | None = None,
               line: bool = True, floor: float = WHITEN_FLOOR):
    """Two passes over `acts` [n, d]: moments of every active (token, unit) code, then,
    with the whitening they define, the moments for the line index.
    Returns (Moments, LineMoments or None)."""
    W = feat.W_units
    L = gram_sqrt(W) if L is None else L
    m = Moments(feat.n_units, feat.unit_size, W.device)
    for i in range(0, len(acts), chunk):
        m.update(*_active(feat, acts[i:i + chunk]), L)
    if not line:
        return m, None
    T = whitener(m, L, floor)
    lm = LineMoments(feat.n_units, feat.unit_size, W.device)
    Ld = L.to(m.s2)
    rms = (Ld @ (m.s2 / m.n.clamp_min(1)[:, None, None]) @ Ld).diagonal(dim1=-2, dim2=-1).sum(-1).sqrt()
    try:                                          # un-gated codes: not every featurizer has them
        feat.preact(acts[:1].float())
        presence = True
    except (NotImplementedError, TypeError):
        presence = False
    for i in range(0, len(acts), chunk):
        x = acts[i:i + chunk].float()
        z = feat.encode(x)
        on = z.norm(dim=-1) > 0
        idx = on.nonzero(as_tuple=False)
        lm.update(idx[:, 1], z[idx[:, 0], idx[:, 1]], T)
        if presence:
            lm.update_presence(feat.preact(x), on, L, rms)
    return m, lm


# ------------------------------------------------------------------ controls
def random_groups(alive_idx, S: int, seed: int = 0) -> torch.Tensor:
    """[P, S]: the alive units, shuffled with the seed and cut into disjoint groups of S."""
    alive = torch.as_tensor(alive_idx, dtype=torch.long).cpu()
    perm = alive[torch.randperm(len(alive), generator=torch.Generator().manual_seed(seed))]
    P = len(perm) // S
    return perm[:P * S].view(P, S)


@torch.no_grad()
def cooccurrence(feat: Featurizer, acts: torch.Tensor, top_idx, chunk: int = 1024) -> torch.Tensor:
    """[M, M] co-firing counts among the units `top_idx` (diagonal = firing counts)."""
    top = torch.as_tensor(top_idx, dtype=torch.long)
    c = None
    for i in range(0, len(acts), chunk):
        z = feat.encode(acts[i:i + chunk].float())
        a = (z.norm(dim=-1) > 0)[:, top.to(z.device)].double()
        c = a.t() @ a if c is None else c + a.t() @ a
    return c


def coactive_groups(cooc: torch.Tensor, order, S: int) -> torch.Tensor:
    """Greedy grouping by Jaccard similarity J_ij = c_ij / (c_ii + c_jj - c_ij).

    cooc [M, M] is indexed like `order` (unit ids, most frequent first). Walking down
    `order`, each unassigned unit takes the S-1 unassigned units of highest J with it.
    Returns unit ids [P, S].
    """
    order = torch.as_tensor(order, dtype=torch.long).cpu()
    c = cooc.double().cpu()
    diag = c.diagonal()
    J = c / (diag[:, None] + diag[None, :] - c).clamp_min(1e-12)
    J.fill_diagonal_(-1.0)
    free = torch.ones(len(order), dtype=torch.bool)
    groups = []
    for i in range(len(order)):
        if not free[i] or int(free.sum()) < S:
            continue
        free[i] = False
        row = torch.where(free, J[i], torch.full_like(J[i], -2.0))
        mates = row.topk(S - 1).indices if S > 1 else torch.empty(0, dtype=torch.long)
        free[mates] = False
        groups.append(torch.cat([torch.tensor([i]), mates]))
    if not groups:
        return torch.empty(0, S, dtype=torch.long)
    return order[torch.stack(groups)]


class PseudoBlocks(Featurizer):
    """An S=1 featurizer seen through groups [P, S] of its units, as if they were blocks.

    A pseudo-block is on when any member fires. Its code is
      sparse (dense=False): the members' codes; a member that did not fire is exactly 0;
      dense  (dense=True):  the members' un-gated encoder output (`base.preact`), i.e. the
                            same KIND of code a real block has: every coordinate holds
                            what its encoder reads, whether or not that unit won the TopK.
    """
    kind = "pseudo"

    def __init__(self, base: Featurizer, groups: torch.Tensor, name: str = "pseudo",
                 dense: bool = False):
        if base.unit_size != 1:
            raise ValueError("pseudo-blocks are built from an S=1 featurizer")
        self.base, self.name, self.layer, self.dense = base, name, base.layer, bool(dense)
        self.groups = groups.long()
        self.d_model, self.n_units, self.unit_size = base.d_model, len(groups), groups.shape[1]
        self.sparse, self.signed = base.sparse, base.signed
        self.describe = (f"{name}: groups of {groups.shape[1]} units of {base.name}"
                         + (", un-gated codes" if dense else ""))

    def encode(self, x):
        z = self.base.encode(x)[..., 0]
        g = self.groups.to(z.device)
        if not self.dense:
            return z[..., g]
        on = (z[..., g] != 0).any(-1, keepdim=True)
        return self.base.preact(x)[..., 0][..., g] * on

    def preact(self, x):
        a = self.base.preact(x)[..., 0]
        return a[..., self.groups.to(a.device)]

    def decode(self, z):
        raise NotImplementedError("pseudo-blocks cover a subset of the units; no decode")

    @property
    def W_units(self):
        W = self.base.W_units[:, 0]
        return W[self.groups.to(W.device)]

    @property
    def bias(self):
        return self.base.bias


def summarize(x) -> dict:
    """Summary of one statistic over units (nan = excluded)."""
    x = np.asarray(x.cpu() if torch.is_tensor(x) else x, dtype=float)
    ok = x[np.isfinite(x)]
    out = {"n_units": int(x.size), "n_used": int(ok.size)}
    if ok.size == 0:
        return dict(out, mean=None, q05=None, q25=None, q50=None, q75=None, q95=None,
                    frac_gt_1p5=None, frac_gt_2p5=None)
    q = np.quantile(ok, [0.05, 0.25, 0.5, 0.75, 0.95])
    return dict(out, mean=float(ok.mean()), q05=float(q[0]), q25=float(q[1]), q50=float(q[2]),
                q75=float(q[3]), q95=float(q[4]), frac_gt_1p5=float((ok > 1.5).mean()),
                frac_gt_2p5=float((ok > 2.5).mean()))


def summarize_units(r: dict, threshold: float = MULTI_DIM_THRESHOLD) -> dict:
    """Summary of one featurizer's blocks at one layer, from an `effective_dims` result.

    {statistic: summarize(...)} for every name in STATS, with the line statistics taken
    over the multi-dimensional blocks only (pr_out > threshold), plus "shares":
        n_enough          blocks with enough samples (the denominator of the shares)
        frac_multi_dim    pr_out > threshold
        frac_continuous   pr_out > threshold and line_index < 0.2
        frac_bundled      pr_out > threshold and line_index > 0.8
        frac_present_continuous   continuous and presence > 0.5 (None without un-gated codes)
    A nearly one-dimensional block is in none of the three, whatever its line index.
    """
    arr = {k: np.asarray(r[k].cpu() if torch.is_tensor(r[k]) else r[k], dtype=float) for k in STATS}
    enough = np.isfinite(arr["pr_out"])
    multi = enough & (arr["pr_out"] > threshold)
    out = {k: summarize(np.where(multi, arr[k], np.nan) if k in LINE_STATS else arr[k]) for k in STATS}
    n = int(enough.sum())
    li = arr["line_index"]
    with np.errstate(invalid="ignore"):
        cont, bund = multi & (li < LINE_CONTINUOUS), multi & (li > LINE_BUNDLED)
        pres = cont & (arr["presence"] > PRESENCE_MIN)
    share = lambda m: float(m.sum() / n) if n else None
    out["shares"] = {"n_enough": n, "n_multi_dim": int(multi.sum()), "threshold": float(threshold),
                     "frac_multi_dim": share(multi), "frac_continuous": share(cont),
                     "frac_bundled": share(bund),
                     "frac_present_continuous": (share(pres) if np.isfinite(arr["presence"]).any()
                                                 else None)}
    return out


def untrained_like(feat: Featurizer, seed: int = 0):
    """A BSF of the same variant, shape and initialisation rule as `feat`, NOT trained,
    with the trained one's normalisation (mu, scale). None if `feat` is not a trained
    TopK-type BSF. The global RNG is left as it was."""
    from .bsf import BSFCodec, TOPK_VARIANTS, build_bsf
    from .featurizers import BSFFeaturizer
    if not isinstance(feat, BSFFeaturizer) or feat.variant not in TOPK_VARIANTS:
        return None
    c = feat.codec
    state = torch.get_rng_state()
    torch.manual_seed(int(seed))
    try:
        model, _ = build_bsf(c.variant, c.d_model, c.n_blocks, c.block_size, int(c.model.l0))
    finally:
        torch.set_rng_state(state)
    out = BSFFeaturizer(BSFCodec(model, c.mu.clone(), c.scale, c.variant, c.device, c.layer),
                        f"untrained_{feat.name}", f"untrained {feat.describe}")
    out.layer = feat.layer
    return out


CONTROL_KINDS = ("random_sparse", "coactive_sparse", "random_dense", "coactive_dense")


class Lazy:
    """A featurizer that `analyse_layer` loads when it needs it and frees right after:
    name and unit size are known beforehand (from the manifest), the weights are not on
    the device until then. With these, one block featurizer (and its untrained copy) or
    the control featurizer is on the device at a time."""

    def __init__(self, name: str, unit_size: int, load):
        self.name, self.unit_size, self.load = name, int(unit_size), load

    def free(self) -> None:
        pass


def _open(h):
    """(featurizer, loaded here?) for a Featurizer or a Lazy handle."""
    return (h.load(), True) if isinstance(h, Lazy) else (h, False)


# ------------------------------------------------------------------ one layer
@torch.no_grad()
def analyse_layer(feats: list, acts: torch.Tensor, control_from: Featurizer | None = None,
                  control_top: int = 4096, min_count: int = 100, seed: int = 0,
                  chunk: int = 1024, untrained: bool = True, sizes: dict | None = None) -> dict:
    """{name: effective_dims dict} for every featurizer with unit_size > 1 and its controls.

    untrained_<name>     (untrained=True) a BSF of the same shape and initialisation, not
                         trained, same normalisation: what the statistics read for a block
                         that has learned nothing.
    From the S=1 featurizer `control_from`, for each distinct block size S:
    random_sparse_S<S>, coactive_sparse_S<S>   groups of units with their gated codes
    random_dense_S<S>,  coactive_dense_S<S>    the same groups with un-gated codes, the
                                               like-for-like control (see PseudoBlocks)
    `sizes`, if a dict is given, receives {name: unit size}.
    `feats` and `control_from` may be `Lazy` handles: each is then loaded when its turn
    comes and freed after it, and a featurizer that is neither a block featurizer nor
    the control is never loaded. The results are the same either way.
    """
    out = {}
    sizes = {} if sizes is None else sizes
    blocks = [f for f in feats if f.unit_size > 1]
    for h in blocks:
        f, owned = _open(h)
        for g in (f, untrained_like(f, seed) if untrained else None):
            if g is None:
                continue
            L = gram_sqrt(g.W_units)
            m, lm = accumulate(g, acts, chunk, L)
            out[g.name] = effective_dims(m, L, min_count, lm)
            sizes[g.name] = g.unit_size
            if g is not f:
                g.free()
        if owned:
            f.free()
    if control_from is None or not blocks:
        return out
    if control_from.unit_size != 1:
        raise ValueError(f"--control-from {control_from.name!r} must have unit size 1")
    control_from, owned = _open(control_from)
    fire = torch.zeros(control_from.n_units, dtype=torch.long)
    for i in range(0, len(acts), chunk):
        fire += (control_from.encode(acts[i:i + chunk].float()).norm(dim=-1) > 0).sum(0).cpu()
    alive = (fire >= min_count).nonzero().flatten()
    top = fire.argsort(descending=True)[:min(control_top, int((fire > 0).sum()))]
    cooc = cooccurrence(control_from, acts, top, chunk) if len(top) else None
    try:                                          # dense controls need the un-gated codes
        control_from.preact(acts[:1].float())
        has_preact = True
    except (NotImplementedError, TypeError):
        has_preact = False
    for S in sorted({f.unit_size for f in blocks}):
        groups = {"random": random_groups(alive, S, seed)}
        if cooc is not None:
            groups["coactive"] = coactive_groups(cooc, top, S)
        for how, g in groups.items():
            if len(g) == 0:
                continue
            for dense in ((False, True) if has_preact else (False,)):
                name = f"{how}_{'dense' if dense else 'sparse'}_S{S}"
                pb = PseudoBlocks(control_from, g, name, dense)
                L = gram_sqrt(pb.W_units)
                m, lm = accumulate(pb, acts, chunk, L)
                out[name] = effective_dims(m, L, min_count, lm)
                sizes[name] = S
    if owned:
        control_from.free()
    return out
