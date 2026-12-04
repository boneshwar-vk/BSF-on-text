"""What do the block statistics read when the answer is known? (CPU, minutes.)

Synthetic "residual streams" with planted structure, featurizers trained on them with the
repo's own trainer (`bsf_train.LayerTrainer`), and the same analysis as script 11
(`block_rank.analyse_layer`, every control included).

Worlds (d dimensions, K one-dimensional features with random unit directions, each on
with its own probability so that about `active` are on per token, log-normal amplitude,
small Gaussian noise):
    lines     nothing else: NO multi-dimensional feature exists
    circles   plus P planted circles: a random 2-D plane each; when on (probability
              `planted_rate`), the token gets  r * (cos t, sin t)  in that plane,
              t uniform, r log-normal around `planted_amp`
    spheres   the same with 3-D planes and points on a 2-sphere
Regimes (`REGIMES`): `uncrowded` (d = 64, 128 features, 2 on per token, strong planted
features) and `crowded` (d = 32, 256 features, 6 on per token, weaker planted features).

Ground truth per block (or pseudo-block): it HOLDS a planted feature if its atoms span
one planted plane: capture = ||F Q_g^T||_F^2 / dim(F) > 0.9, Q_g an orthonormal basis of
the block's atoms, F the plane. `true_frac_planted` is the share of such blocks among the
blocks with enough samples; `frac_planes_recovered` the share of planes some block
holds. For an S=1 featurizer the best dim(F) single units stand in for a block.

A share statistic of script 11 (`frac_continuous`, `frac_present_continuous`) is RIGHT
if it equals `true_frac_planted`: 0 in `lines`, the planted share in `circles`, for the
trained BSF and for every like-for-like control (untrained BSF, dense pseudo-blocks).
`verdict` reports the largest absolute error per regime, block size and statistic, and
whether the cell is informative at all (the trained BSF holds planted features).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from .block_rank import (CONTROL_KINDS, LINE_CONTINUOUS, MULTI_DIM_THRESHOLD, PRESENCE_MIN,
                         PseudoBlocks, analyse_layer, coactive_groups, cooccurrence, random_groups,
                         summarize_units, untrained_like)
from .bsf import BSFCodec
from .bsf_train import LayerTrainer, norm_stats
from .featurizers import BSFFeaturizer, Featurizer

WORLDS = ("lines", "circles", "spheres")
PLANTED_DIM = {"lines": 0, "circles": 2, "spheres": 3}
CAPTURE_MIN = 0.9                   # a block holds a plane above this capture
REGIMES = {
    "uncrowded": {"d": 64, "n_features": 128, "atoms": 192, "active_coords": 4,
                  "world": {"active": 2.0, "n_planted": 16, "planted_rate": 0.08, "planted_amp": 2.5}},
    "crowded": {"d": 32, "n_features": 256, "atoms": 256, "active_coords": 8,
                "world": {"active": 6.0, "n_planted": 24, "planted_rate": 0.12, "planted_amp": 1.3}},
}


@dataclass
class World:
    kind: str
    d: int
    feats: torch.Tensor             # [K, d] unit directions of the 1-D features
    p: torch.Tensor                 # [K] probability that each is on
    planes: torch.Tensor | None     # [P, m, d] orthonormal frames of the planted features
    planted_rate: float
    planted_amp: float
    line_scale: float
    noise: float

    def sample(self, n: int, seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(int(seed))
        on = torch.rand(n, len(self.p), generator=g) < self.p
        amp = torch.exp(0.3 * torch.randn(n, len(self.p), generator=g)) * on
        x = self.line_scale * (amp @ self.feats) + self.noise * torch.randn(n, self.d, generator=g)
        if self.planes is not None:
            P, m, _ = self.planes.shape
            pts = torch.nn.functional.normalize(torch.randn(n, P, m, generator=g), dim=-1)
            r = self.planted_amp * torch.exp(0.15 * torch.randn(n, P, 1, generator=g))
            pon = (torch.rand(n, P, 1, generator=g) < self.planted_rate)
            x = x + torch.einsum("npm,pmd->nd", pts * r * pon, self.planes)
        return x


def make_world(kind: str, d: int = 32, n_features: int = 256, active: float = 6.0,
               n_planted: int = 24, planted_rate: float = 0.12, planted_amp: float = 1.3,
               noise: float = 0.05, seed: int = 0) -> World:
    if kind not in WORLDS:
        raise ValueError(f"world must be one of {WORLDS}, got {kind!r}")
    g = torch.Generator().manual_seed(int(seed))
    feats = torch.nn.functional.normalize(torch.randn(n_features, d, generator=g), dim=1)
    p = 1.0 / torch.arange(1, n_features + 1).float() ** 0.7
    p = p / p.sum() * float(active)
    m = PLANTED_DIM[kind]
    planes = None
    if m:
        planes = torch.linalg.qr(torch.randn(n_planted, d, m, generator=g))[0].transpose(1, 2)
    return World(kind, d, feats, p, planes, planted_rate, planted_amp, 0.7 if m else 1.0, noise)


def train_featurizer(X: torch.Tensor, n_groups: int, group_size: int, l0: int, steps: int = 2000,
                     seed: int = 0, variant: str = "vanilla", batch: int = 256, lr: float = 3e-3,
                     name: str | None = None) -> BSFFeaturizer:
    """A featurizer trained on X [n, d] with the repo's LayerTrainer (default recipe, no AuxK)."""
    state = torch.get_rng_state()
    torch.manual_seed(int(seed))
    try:
        b = SimpleNamespace(variant=variant, n_groups=n_groups, group_size=group_size, l0=l0)
        t = SimpleNamespace(lr=lr, warmup=0.05, snr=0.0, dead_window_tokens=10 ** 12)
        tr = LayerTrainer(0, b, t, X.shape[1], total_steps=max(int(steps), 1), device="cpu")
        tr.set_norm(*norm_stats(X))
        for _ in range(int(steps)):
            tr.train_step(X[torch.randint(0, len(X), (batch,))])
    finally:
        torch.set_rng_state(state)
    codec = BSFCodec(tr.model, tr.mu, tr.scale, variant, "cpu", 0)
    return BSFFeaturizer(codec, name or f"{variant}_S{group_size}",
                         f"{variant} G={n_groups} S={group_size} l0={l0}")


@torch.no_grad()
def nmse(feat: Featurizer, X: torch.Tensor) -> float:
    return float((X - feat.reconstruct(X)).pow(2).sum() / (X - X.mean(0)).pow(2).sum())


# ------------------------------------------------------------------ recovery of planted planes
@torch.no_grad()
def capture_matrix(W_units: torch.Tensor, planes: torch.Tensor) -> torch.Tensor:
    """[P, G]: capture of every planted plane by every block (unit size > 1)."""
    U, s, Vh = torch.linalg.svd(W_units.double(), full_matrices=False)     # Vh [G, S, d]
    Q = Vh * (s > 1e-8 * s[:, :1]).unsqueeze(-1)
    return torch.einsum("pmd,gsd->pgms", planes.double(), Q).pow(2).sum((-1, -2)) / planes.shape[1]


@torch.no_grad()
def plane_capture(W_units: torch.Tensor, planes: torch.Tensor) -> torch.Tensor:
    """[P]: for each planted plane the best capture over the units.

    Unit size S > 1: capture by one block. S = 1: by the span of the dim(F) single units
    with the largest projection on the plane (equal subspace size).
    """
    W, F = W_units.double(), planes.double()
    P, m, _ = F.shape
    if W.shape[1] > 1:
        return capture_matrix(W, F).max(1).values
    proj = torch.einsum("pmd,gd->pgm", F, W[:, 0]).pow(2).sum(-1)           # [P, G]
    best = proj.topk(min(m, W.shape[0]), dim=1).indices                     # [P, m]
    out = []
    for i in range(P):
        Q = torch.linalg.qr(W[best[i], 0].t())[0].t()                       # [m, d]
        out.append((F[i] @ Q.t()).pow(2).sum() / m)
    return torch.stack(out)


# ------------------------------------------------------------------ one world
ROW_KEYS = ("regime", "world", "name", "role", "S", "n_blocks", "n_enough", "nmse", "pr_out_q50",
            "line_index_q50", "presence_q50", "frac_multi_dim", "frac_continuous", "frac_bundled",
            "frac_present_continuous", "true_frac_planted", "precision", "recall",
            "frac_planes_recovered")
CSV_COLS = ROW_KEYS


def _row(regime, world, feat, role, dims, planes, err=None) -> dict:
    """One row of the table from an `effective_dims` result and the ground truth."""
    s = summarize_units(dims)
    sh = s["shares"]
    pr, li, pz = (np.asarray(dims[k], dtype=float) for k in ("pr_out", "line_index", "presence"))
    ok = np.isfinite(pr)
    row = dict.fromkeys(ROW_KEYS)
    row.update(regime=regime, world=world, name=feat.name, role=role, S=int(feat.unit_size),
               n_blocks=int(len(pr)), n_enough=sh["n_enough"], nmse=err,
               pr_out_q50=s["pr_out"]["q50"], line_index_q50=s["line_index"]["q50"],
               presence_q50=s["presence"]["q50"], **{k: sh[k] for k in (
                   "frac_multi_dim", "frac_continuous", "frac_bundled", "frac_present_continuous")})
    truth = np.zeros(len(pr), dtype=bool)
    if planes is not None:
        cap = capture_matrix(feat.W_units, planes)
        truth = (cap.max(0).values > CAPTURE_MIN).cpu().numpy()
        row["frac_planes_recovered"] = float((cap[:, torch.as_tensor(ok)].max(1).values > CAPTURE_MIN)
                                             .float().mean()) if ok.any() else 0.0
    row["true_frac_planted"] = float(truth[ok].mean()) if ok.any() else None
    with np.errstate(invalid="ignore"):
        hit = ok & (pr > MULTI_DIM_THRESHOLD) & (li < LINE_CONTINUOUS) & (pz > PRESENCE_MIN)
    if truth[ok].any():                           # of the blocks called present-and-continuous
        row["precision"] = float((hit & truth).sum() / hit.sum()) if hit.any() else None
        row["recall"] = float((hit & truth).sum() / (truth & ok).sum())
    return row


def run_world(kind: str, regime: str = "uncrowded", sizes=(2, 4), n_train: int = 60000,
              n_test: int = 20000, steps: int = 4000, seed: int = 0, control_top: int = 128,
              min_count: int = 100, log=print) -> list:
    """Rows (dicts) for one world: the trained S=1 featurizer, every trained block
    featurizer, its untrained twin and the four pseudo-block controls per block size."""
    R = REGIMES[regime]
    w = make_world(kind, R["d"], R["n_features"], seed=seed, **R["world"])
    Xtr, Xte = w.sample(n_train, seed + 1), w.sample(n_test, seed + 2)
    s1 = train_featurizer(Xtr, R["atoms"], 1, R["active_coords"], steps, seed, name="s1")
    blocks = [train_featurizer(Xtr, R["atoms"] // S, S, max(1, R["active_coords"] // S), steps, seed,
                               name=f"bsf_S{S}") for S in sizes]
    res = analyse_layer(blocks, Xte, s1, control_top, min_count, seed, chunk=4000)
    row1 = dict.fromkeys(ROW_KEYS)
    row1.update(regime=regime, world=kind, name="s1", role="trained_s1", S=1, n_blocks=s1.n_units,
                nmse=nmse(s1, Xte))
    if w.planes is not None:
        row1["frac_planes_recovered"] = float((plane_capture(s1.W_units, w.planes) > CAPTURE_MIN)
                                              .float().mean())
    rows = [row1]
    # the same groups analyse_layer built (same rule, same seed), for the ground truth
    fire = (s1.encode(Xte)[..., 0] != 0).sum(0)
    alive = (fire >= min_count).nonzero().flatten()
    top = fire.argsort(descending=True)[:min(control_top, int((fire > 0).sum()))]
    cooc = cooccurrence(s1, Xte, top, 4000)
    for f in blocks:
        S = f.unit_size
        un = untrained_like(f, seed)
        rows.append(_row(regime, kind, f, "trained", res[f.name], w.planes, nmse(f, Xte)))
        rows.append(_row(regime, kind, un, "untrained", res[un.name], w.planes, nmse(un, Xte)))
        for how, grp in (("random", random_groups(alive, S, seed)),
                         ("coactive", coactive_groups(cooc, top, S))):
            for dense in (False, True):
                name = f"{how}_{'dense' if dense else 'sparse'}_S{S}"
                if name in res:
                    rows.append(_row(regime, kind, PseudoBlocks(s1, grp, name, dense),
                                     name.rsplit("_S", 1)[0], res[name], w.planes))
    for r in rows:
        log(f"  {regime:9s} {kind:7s} {r['name']:20s} nMSE {_f(r['nmse'])} pr_out {_f(r['pr_out_q50'])} "
            f"line {_f(r['line_index_q50'])} presence {_f(r['presence_q50'])} | continuous "
            f"{_f(r['frac_continuous'])} present&continuous {_f(r['frac_present_continuous'])} "
            f"TRUTH {_f(r['true_frac_planted'])} | precision {_f(r['precision'])} recall "
            f"{_f(r['recall'])} planes {_f(r['frac_planes_recovered'])}")
    return rows


def _f(v) -> str:
    return "  -  " if v is None else f"{v:5.2f}"


STATISTICS = ("frac_continuous", "frac_present_continuous")
LIKE_FOR_LIKE = ("trained", "untrained", "random_dense", "coactive_dense")


def verdict(rows: list, tol: float = 0.1) -> dict:
    """Per regime, block size and statistic: the largest |statistic - true_frac_planted|
    over the trained BSF and its like-for-like controls, in `lines` and `circles`.

    informative   the trained BSF holds planted circles (true share > tol)
    passes        informative and the largest error <= tol
    """
    out = {}
    for regime in sorted({r["regime"] for r in rows}):
        for S in sorted({r["S"] for r in rows if r["role"] == "trained"}):
            sel = [r for r in rows if r["regime"] == regime and r["S"] == S
                   and r["role"] in LIKE_FOR_LIKE and r["world"] in ("lines", "circles")]
            tc = next((r for r in sel if r["role"] == "trained" and r["world"] == "circles"), None)
            tl = next((r for r in sel if r["role"] == "trained" and r["world"] == "lines"), None)
            if tc is None or tl is None:
                continue
            for stat in STATISTICS:
                errs = {f"{r['role']}_{r['world']}": abs(r[stat] - r["true_frac_planted"])
                        for r in sel if r[stat] is not None and r["true_frac_planted"] is not None}
                worst = max(errs, key=errs.get)
                info = bool(tc["true_frac_planted"] > tol)
                out[f"{regime}/S{S}/{stat}"] = {
                    "trained_lines": tl[stat], "trained_circles": tc[stat],
                    "truth_circles": tc["true_frac_planted"], "recall_circles": tc["recall"],
                    "max_abs_error": float(errs[worst]), "worst_row": worst,
                    "informative": info, "passes": bool(info and errs[worst] <= tol)}
    return {"tol": tol, "cells": out, "passing": sorted(k for k, v in out.items() if v["passes"])}


def calibrate(worlds=WORLDS, regimes=tuple(REGIMES), log=print, **kw) -> dict:
    rows = []
    for regime in regimes:
        for k in worlds:
            rows += run_world(k, regime, log=log, **kw)
    return {"rows": rows, "verdict": verdict(rows)}


def plot(rows: list, path) -> None:
    """Statistic against ground truth: one row of panels per regime, one column per block
    size; bars = frac_continuous, frac_present_continuous and the true share, per role, for
    the worlds `lines` and `circles`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    roles = ("trained", "untrained") + CONTROL_KINDS
    regimes = sorted({r["regime"] for r in rows}, key=list(REGIMES).index)
    sizes = sorted({r["S"] for r in rows if r["S"] > 1})
    worlds = [w for w in ("lines", "circles") if any(r["world"] == w for r in rows)]
    by = {(r["regime"], r["world"], r["role"], r["S"]): r for r in rows}
    series = (("frac_continuous", "continuous"), ("frac_present_continuous", "present and continuous"),
              ("true_frac_planted", "truth: holds a planted feature"))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(len(regimes), len(sizes) * len(worlds), squeeze=False, sharey=True,
                             figsize=(3.6 * len(sizes) * len(worlds), 3.0 * len(regimes)))
    for i, regime in enumerate(regimes):
        for j, (S, world) in enumerate((S, w) for S in sizes for w in worlds):
            ax = axes[i][j]
            for k, (key, label) in enumerate(series):
                v = [(by.get((regime, world, role, S)) or {}).get(key) for role in roles]
                ax.bar(np.arange(len(roles)) + (k - 1) * 0.27, [0 if u is None else u for u in v], 0.27,
                       color=colors[k], label=label if (i == 0 and j == 0) else None)
            ax.set_xticks(range(len(roles)))
            ax.set_xticklabels(roles, rotation=40, ha="right", fontsize=7)
            ax.set_ylim(0, 1.05)
            ax.set_title(f"{regime}, world {world}, S={S}", fontsize=9)
    axes[0][0].set_ylabel("share of blocks")
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
