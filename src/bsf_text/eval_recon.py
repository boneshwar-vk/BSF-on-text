"""Featurizer health and spliced-in loss on held-out text. Same tokens for every featurizer.

Health (per featurizer and layer), x = residual at the valid positions:
    nMSE       = sum ||x - x_hat||^2 / sum ||x - mean(x)||^2       (as bsf_train.evaluate)
    l0_units   = mean number of units with a non-zero code per token
    l0_coords  = mean number of non-zero coordinates per token
    dead_frac  = share of units with no non-zero code in the tokens examined
    dead_curve = the same after the first 65,536 / 262,144 / 1,048,576 / 4,194,304 tokens
    freq       = firings / tokens, per unit (quantiles are reported)

Spliced-in loss. Rows are [BOS] + ctx-1 tokens. At one layer the block output at every
valid position (not position 0, not BOS/pad) is replaced by
    featurizer: decode(encode(x))  (float32, raw units, cast back)
    zero:       0
    mean:       the mean residual of the health tokens at this layer
and the model's own logits give the next-token cross-entropy:
    CE        = sum over rows and positions t in [1, T-2] of -log p(ids[t+1]) / count
    delta_ce  = CE_spliced - CE_clean
    flr_zero  = (CE_zero - CE_spliced) / (CE_zero - CE_clean)
    flr_mean  = (CE_mean - CE_spliced) / (CE_mean - CE_clean)
Confidence intervals: bootstrap over rows.
"""
from __future__ import annotations
from typing import Callable, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from . import bsf_train
from .evaltext import iter_acts

CHECKPOINTS = (65_536, 262_144, 1_048_576, 4_194_304)


class ResidStats:
    """Streaming mean and total sum of squares of the residual at one layer."""

    def __init__(self, d: int, device="cpu"):
        self.s1 = torch.zeros(d, dtype=torch.float64, device=device)
        self.s2 = 0.0
        self.n = 0

    def update(self, x: torch.Tensor) -> None:
        x = x.to(self.s1.device).double()
        self.s1 += x.sum(0)
        self.s2 += float((x * x).sum())
        self.n += len(x)

    @property
    def mean(self) -> torch.Tensor:
        return (self.s1 / max(self.n, 1)).float()

    @property
    def ss_tot(self) -> float:
        """sum ||x - mean||^2 = sum ||x||^2 - n ||mean||^2"""
        return self.s2 - float((self.s1 * self.s1).sum()) / max(self.n, 1)


class Health:
    """Streaming reconstruction and firing statistics of one featurizer at one layer."""

    def __init__(self, n_units: int, d: int, sparse: bool = True, device="cpu",
                 checkpoints=CHECKPOINTS):
        self.n_units, self.d, self.sparse = int(n_units), int(d), bool(sparse)
        self.fire = torch.zeros(n_units, dtype=torch.long, device=device)
        self.se = self.l0_units = self.l0_coords = 0.0
        self.n = 0
        self.checkpoints = sorted(int(c) for c in checkpoints)
        self.curve: List[dict] = []

    def update(self, x: torch.Tensor, z: torch.Tensor, x_hat: torch.Tensor) -> None:
        """x, x_hat: [n, d]; z: [n, n_units, unit_size]."""
        x = x.to(x_hat.device, torch.float32)
        self.se += float((x - x_hat).double().pow(2).sum())
        act = z.norm(dim=-1) > 0                                   # [n, n_units]
        self.l0_units += float(act.sum())
        self.l0_coords += float((z != 0).sum())
        n = len(x)
        for c in self.checkpoints:                                 # exact at the checkpoint
            if self.n < c <= self.n + n:
                ever = self.fire.to(act.device) + act[:c - self.n].sum(0)
                self.curve.append({"tokens": c, "dead_frac": float((ever == 0).float().mean())})
        self.fire += act.sum(0).to(self.fire.device)
        self.n += n

    def result(self, ss_tot: float) -> dict:
        n = max(self.n, 1)
        nmse = self.se / max(ss_tot, 1e-12)
        freq = self.fire.double().cpu().numpy() / n
        q = np.quantile(freq, [0.01, 0.10, 0.50, 0.90, 0.99])
        dead = float((self.fire == 0).float().mean())
        return {"nmse": nmse, "fve": 1.0 - nmse, "l0_units": self.l0_units / n,
                "l0_coords": self.l0_coords / n, "dead_frac": dead, "n_tokens": self.n,
                "dead_frac_def": "share of units with no non-zero code in n_tokens held-out tokens",
                "dead_curve": self.curve + ([] if self.curve and self.curve[-1]["tokens"] == self.n
                                            else [{"tokens": self.n, "dead_frac": dead}]),
                "freq_quantiles": dict(zip(("q01", "q10", "q50", "q90", "q99"), map(float, q)))}


# ------------------------------------------------------------------ splicing
@torch.no_grad()
def run_replaced(model, ids: torch.Tensor, layer: int, fn: Callable | None,
                 mask: torch.Tensor) -> torch.Tensor:
    """Logits of a full forward with the output of block `layer` replaced at `mask`.

    fn: [n, d] float32 -> [n, d]; None = clean run. The hook returns the block output
    with h[mask] = fn(h[mask].float()) cast back to h's dtype, keeping the tuple if the
    block returns one. Position 0 and BOS/pad positions are outside `mask` by
    construction (bsf_train.valid_mask) and are never replaced.
    """
    handle = None
    if fn is not None:
        def hook(mod, inp, outp):
            h = outp[0] if isinstance(outp, tuple) else outp
            h = h.clone()
            h[mask] = fn(h[mask].float()).to(h.device, h.dtype)
            return (h,) + tuple(outp[1:]) if isinstance(outp, tuple) else h
        handle = model.model.layers[layer].register_forward_hook(hook)
    try:
        out = model(ids, use_cache=False)
    finally:
        if handle is not None:
            handle.remove()
    return out.logits if hasattr(out, "logits") else out


def ce_rows(logits: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor):
    """Per-row cross-entropy sum and count, [B] float64 each.

    Position t (1 <= t <= T-2) predicts ids[t+1]; it counts if both t and t+1 are valid.
    """
    keep = mask[:, 1:-1] & mask[:, 2:]
    sums = torch.zeros(len(ids), dtype=torch.float64)
    for b in range(len(ids)):                                      # row by row: vocab is large
        ce = F.cross_entropy(logits[b, 1:-1].float(), ids[b, 2:], reduction="none")
        sums[b] = float((ce.double() * keep[b]).sum())
    return sums, keep.sum(1).double().cpu()


def splice_metrics(ce_clean: float, ce_spliced: float, ce_zero: float, ce_mean: float) -> dict:
    return {"delta_ce": ce_spliced - ce_clean,
            "flr_zero": (ce_zero - ce_spliced) / (ce_zero - ce_clean),
            "flr_mean": (ce_mean - ce_spliced) / (ce_mean - ce_clean)}


def boot_delta_ce(sum_a, sum_b, cnt, B: int = 1000, seed: int = 0) -> list:
    """95% row-bootstrap interval of CE_a - CE_b (both over the same rows)."""
    sum_a, sum_b, cnt = (np.asarray(v, float) for v in (sum_a, sum_b, cnt))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cnt), (B, len(cnt)))
    d = (sum_a[idx].sum(1) - sum_b[idx].sum(1)) / cnt[idx].sum(1)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


RAW_TOL = 1e-6


@torch.no_grad()
def raw_self_check(gemma, ids: torch.Tensor, layer: int, tol: float = RAW_TOL) -> float:
    """Splice the residual back in UNCHANGED at `layer` on one batch and compare the loss
    with the clean run. Returns |delta CE|; raises if it is above `tol`.

    This is the test that the hook replaces the right tensor at the right positions and
    that the float32 round trip is lossless. It costs two forwards, so it runs before the
    long passes. `tol` is not 0 because two forwards on a GPU need not be bit-identical.
    """
    tok = gemma.tok
    m = bsf_train.valid_mask(ids, tok.bos_token_id, tok.pad_token_id)
    clean, cnt = ce_rows(run_replaced(gemma.model, ids, layer, None, m), ids, m)
    same, _ = ce_rows(run_replaced(gemma.model, ids, layer, lambda h: h, m), ids, m)
    d = abs(float(same.sum() - clean.sum())) / max(float(cnt.sum()), 1.0)
    if not d <= tol:                                   # also catches nan
        raise AssertionError(
            f"raw self-check failed at layer {layer}: splicing the residual back unchanged "
            f"moved the loss by {d:.3g} nats per token (tolerance {tol:g}). The splice hook "
            "or the dtype round trip is wrong; nothing else was run. (--raw-tol to change.)")
    return d


# ------------------------------------------------------------------ main loop
@torch.no_grad()
def run_eval(gemma, rows: List[torch.Tensor], n_splice_rows: int, layers: List[int],
             load_feats: Callable, batch_rows: int = 8, chunk: int = 4096, boot: int = 1000,
             seed: int = 0, checkpoints=CHECKPOINTS, log: Callable = print,
             raw_tol: float = RAW_TOL, max_loaded: int | None = None) -> tuple:
    """Health on all `rows`, splicing on the first `n_splice_rows` of them.

    load_feats: either a function layer -> list of Featurizer (all loaded at once), or a
    list of functions layer -> Featurizer, one per featurizer. Featurizers are freed here.
    max_loaded (needs the list form): at most that many featurizers are on the device at
    a time. They are processed in groups, each with its own pass over the SAME rows, so
    every number is the one the all-at-once call gives; the price is one more set of
    model forwards per group. The layer statistics (mean, total variance, zero and mean
    ablation) are computed once, with the first group.
    Returns (result dict, {layer: {name: per-row CE sums, "count": counts}}).
    Before anything long, `raw_self_check` runs on the first batch at every layer.
    """
    tok = gemma.tok
    mask_of = lambda ids: bsf_train.valid_mask(ids, tok.bos_token_id, tok.pad_token_id)
    splice = rows[:n_splice_rows]
    batches = [torch.stack(splice[i:i + batch_rows]).to(gemma.device)
               for i in range(0, len(splice), batch_rows)]

    def ce_of(layer, fn):
        s, c = [], []
        for ids in batches:
            m = mask_of(ids)
            a, b = ce_rows(run_replaced(gemma.model, ids, layer, fn, m), ids, m)
            s.append(a)
            c.append(b)
        return torch.cat(s).numpy(), torch.cat(c).numpy()

    def groups(layer):
        """Lists of loaded featurizers: one list (all of them), or groups of max_loaded."""
        if callable(load_feats):
            if max_loaded:
                raise ValueError("max_loaded needs load_feats as a list of per-featurizer loaders")
            yield load_feats(layer)
            return
        loaders = list(load_feats)
        n = max(1, int(max_loaded)) if max_loaded else max(1, len(loaders))
        for i in range(0, max(1, len(loaders)), n):
            yield [ld(layer) for ld in loaders[i:i + n]]

    worst = max(raw_self_check(gemma, batches[0], layer, raw_tol) for layer in layers)
    log(f"raw self-check passed at layers {list(layers)} (largest |delta CE| {worst:.2g}, "
        f"tolerance {raw_tol:g})")
    clean, cnt = ce_of(0, None)
    ce_clean = float(clean.sum() / cnt.sum())
    log(f"clean CE {ce_clean:.4f} over {len(splice)} rows, {int(cnt.sum()):,} predicted tokens")
    res = {"ce_clean": ce_clean, "raw_self_check": {"max_abs_delta_ce": worst, "tol": raw_tol},
           "n_splice_rows": len(splice),
           "n_splice_tokens": int(cnt.sum()), "layers": {}}
    per_row: Dict[int, dict] = {}
    for layer in layers:
        stats, out = None, None
        for gi, feats in enumerate(groups(layer)):
            health = {}
            for _, _, acts in iter_acts(gemma, rows, [layer], batch_rows):
                x = acts[layer].float()
                if gi == 0 and stats is None:
                    stats = ResidStats(x.shape[1], x.device)
                if not health:
                    health = {f.name: Health(f.n_units, x.shape[1], f.sparse, x.device, checkpoints)
                              for f in feats}
                if gi == 0:                        # layer statistics: once, with the first group
                    stats.update(x)
                for f in feats:
                    for i in range(0, len(x), chunk):
                        xc = x[i:i + chunk]
                        z = f.encode(xc)
                        health[f.name].update(xc, z, f.decode(z))
            if gi == 0:
                mean = stats.mean
                zero, _ = ce_of(layer, lambda h: torch.zeros_like(h))
                mabl, _ = ce_of(layer, lambda h: mean.to(h.device).expand_as(h))
                ce_zero, ce_mean = float(zero.sum() / cnt.sum()), float(mabl.sum() / cnt.sum())
                out = {"ce_zero": ce_zero, "ce_mean": ce_mean, "n_health_tokens": stats.n,
                       "featurizers": {}}
                per_row[layer] = {"clean": clean, "count": cnt, "zero": zero, "mean": mabl}
            for f in feats:
                sp, _ = ce_of(layer, f.reconstruct)
                ce_sp = float(sp.sum() / cnt.sum())
                r = {"kind": f.kind, "describe": f.describe, "n_units": f.n_units,
                     "unit_size": f.unit_size, **health[f.name].result(stats.ss_tot),
                     "ce_spliced": ce_sp, **splice_metrics(ce_clean, ce_sp, ce_zero, ce_mean),
                     "delta_ce_ci": boot_delta_ce(sp, clean, cnt, boot, seed)}
                out["featurizers"][f.name] = r
                per_row[layer][f.name] = sp
                log(f"  L{layer} {f.name:12s} nMSE={r['nmse']:.4f} L0={r['l0_units']:.1f} "
                    f"dead={r['dead_frac']:.3f} dCE={r['delta_ce']:+.4f} "
                    f"FLR(zero)={r['flr_zero']:.4f} FLR(mean)={r['flr_mean']:.4f}")
                if f.kind == "raw":            # self-check on all rows: the identity changes nothing
                    if (r["nmse"] != 0.0 or abs(r["delta_ce"]) > raw_tol
                            or abs(r["flr_zero"] - 1) > raw_tol or abs(r["flr_mean"] - 1) > raw_tol):
                        raise AssertionError(
                            f"raw featurizer at L{layer}: nMSE {r['nmse']}, delta CE {r['delta_ce']}, "
                            f"FLR(zero) {r['flr_zero']}, FLR(mean) {r['flr_mean']}; expected 0, 0, 1, 1 "
                            f"within {raw_tol:g}. The splice hook is broken.")
                f.free()
        res["layers"][str(layer)] = out
    return res, per_row


CSV_COLS = ("layer", "featurizer", "kind", "n_units", "unit_size", "nmse", "l0_units", "l0_coords",
            "dead_frac", "ce_clean", "ce_spliced", "delta_ce", "ci_lo", "ci_hi", "ce_zero",
            "ce_mean", "flr_zero", "flr_mean")


def csv_rows(res: dict) -> list:
    out = []
    for layer, L in res["layers"].items():
        for name, r in L["featurizers"].items():
            out.append({"layer": int(layer), "featurizer": name, **{k: r[k] for k in (
                "kind", "n_units", "unit_size", "nmse", "l0_units", "l0_coords", "dead_frac",
                "ce_spliced", "delta_ce", "flr_zero", "flr_mean")},
                "ce_clean": res["ce_clean"], "ci_lo": r["delta_ce_ci"][0],
                "ci_hi": r["delta_ce_ci"][1], "ce_zero": L["ce_zero"], "ce_mean": L["ce_mean"]})
    return out


def plot_eval(res: dict, out_dir) -> None:
    """nmse_vs_delta_ce.png and dead_vs_tokens.png (one panel per layer)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path
    out_dir = Path(out_dir)
    layers = list(res["layers"])
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    names = sorted({n for L in res["layers"].values() for n in L["featurizers"]})
    col = {n: colors[i % len(colors)] for i, n in enumerate(names)}
    for fname, draw in (("nmse_vs_delta_ce.png", "scatter"), ("dead_vs_tokens.png", "dead")):
        fig, axes = plt.subplots(1, len(layers), figsize=(4.6 * len(layers), 3.8), squeeze=False)
        for ax, layer in zip(axes[0], layers):
            for n, r in res["layers"][layer]["featurizers"].items():
                if draw == "scatter":
                    lo, hi = r["delta_ce_ci"]
                    ax.errorbar(r["nmse"], r["delta_ce"], yerr=[[r["delta_ce"] - lo], [hi - r["delta_ce"]]],
                                fmt="o", color=col[n], label=n, capsize=2)
                elif r["kind"] != "raw":
                    ax.plot([c["tokens"] for c in r["dead_curve"]],
                            [c["dead_frac"] for c in r["dead_curve"]], marker="o", ms=3,
                            color=col[n], label=n)
            ax.set_title(f"layer {layer}")
            if draw == "scatter":
                ax.set_xlabel("nMSE (held-out)")
                ax.set_ylabel("delta CE (spliced - clean, nats)")
            else:
                ax.set_xscale("log")
                ax.set_xlabel("held-out tokens examined")
                ax.set_ylabel("share of units that never fired")
                ax.set_ylim(-0.02, 1.02)
            ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=150)
        plt.close(fig)
