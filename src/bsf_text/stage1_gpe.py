"""Stage I — Geometric Potential Energy and phase-zone localisation.

    E(l,t)  = || f(z(r_l^t)) - mu_truth_l ||^2   z = BSF code [G, S] in raw units, not x_hat
              f = block norms ||z_g|| (G-d, gpe.space=block_norm, default) or
                  flattened coords (G*S-d, gpe.space=coords). (hallusae: s, 131,072-d.)
    dE_l    = E_H[E_l] - E_F[E_l]
    gamma_l = (dE_l - dE_{l-1}) / dE_{l-1} * 100
    l_start = min{ l | gamma_l>0, gamma_{l+1}>0, gamma_{l+2}>0 }
    l_end   = argmax_{l >= l_start} dE_l

mu_truth is computed on TRAIN-SPLIT FACTUAL SAMPLES ONLY. Using all samples leaks
the test set into Stage I and inflates every downstream number.

Memory note: we never materialise per-sample code vectors for the whole corpus.
mu is accumulated streaming (one G or G*S float64 accumulator per layer, <= 1 MB at
the default G=32768, S=4), then energies are computed in a second streaming pass.

Layer bookkeeping: E has one column per TRAINED layer (manifest order). Everything
in the zone-math section works in COLUMN INDICES; the helpers at the bottom map
indices <-> layer ids. With a contiguous trained set the two differ by an offset.
"""
from __future__ import annotations
import numpy as np
import torch


# ---------------------------------------------------------------- mu_truth
class MuAccumulator:
    """Streaming mean of sparse feature vectors for one layer."""

    def __init__(self, d_sae: int, device="cuda:0"):
        self.sum = torch.zeros(d_sae, dtype=torch.float64, device=device)
        self.n = 0

    def update(self, s: torch.Tensor) -> None:
        """s: [B, d_sae] or [d_sae]"""
        if s.dim() == 1:
            s = s.unsqueeze(0)
        self.sum += s.double().sum(0)
        self.n += s.shape[0]

    def mean(self) -> torch.Tensor:
        if self.n == 0:
            raise RuntimeError("mu_truth accumulator is empty — no factual train samples?")
        return (self.sum / self.n).float()


@torch.no_grad()
def gpe(s: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """Squared euclidean distance to the truth attractor. s:[B,d] mu:[d] -> [B]"""
    if s.dim() == 1:
        s = s.unsqueeze(0)
    d = s - mu.unsqueeze(0)
    return (d * d).sum(-1)


# ------------------------------------------------------- zone localisation
def growth_rates(dE: np.ndarray, eps_rel: float = 1e-3, mode: str = "floored") -> np.ndarray:
    """gamma_l in percent. gamma[0] is undefined -> nan.

    mode="floored" (default): the |dE|-floored rate described below.
    mode="signed": the paper's literal Eq. 4, dividing by the SIGNED dE_{l-1};
    an exactly-zero denominator gives nan. Reported alongside for comparison.

    ---------------------------------------------------------------------------
    UNDOCUMENTED FRAGILITY IN THE PAPER (a judgment call of this implementation).

    Eq. 4 is gamma_l = (dE_l - dE_{l-1}) / dE_{l-1}. In the stable phase the paper
    itself says dE is "near-zero with random fluctuations", so dE_{l-1} is small
    AND FREELY SIGNED. That breaks Eq. 4 two ways:

      1. dE_{l-1} < 0  ->  a RISING energy gap yields a NEGATIVE gamma. The
         k-consecutive-positive criterion then misses the true onset.
      2. dE_{l-1} ~ 0  ->  the ratio explodes or is nan. A naive absolute-epsilon
         guard (what the plan proposes) turns gamma_23 into nan and the zone comes
         out as L24-35 — an off-by-one that silently shifts every later number.

    Resolution: divide by |dE_{l-1}| floored at a fraction of the curve's own
    scale. Then sign(gamma) always tracks sign of the increment, early-layer noise
    cannot produce spurious huge rates, and the onset is recovered exactly.
    ---------------------------------------------------------------------------
    """
    dE = np.asarray(dE, dtype=float)
    g = np.full_like(dE, np.nan)
    if mode == "signed":
        with np.errstate(divide="ignore", invalid="ignore"):
            g[1:] = (dE[1:] - dE[:-1]) / dE[:-1] * 100.0
        g[~np.isfinite(g)] = np.nan
        return g
    if mode != "floored":
        raise ValueError(f"unknown growth-rate mode {mode!r}")
    scale = np.max(np.abs(dE))
    floor = max(eps_rel * scale, np.finfo(float).tiny)
    denom = np.maximum(np.abs(dE[:-1]), floor)
    g[1:] = (dE[1:] - dE[:-1]) / denom * 100.0
    return g


def localize_zone(dE: np.ndarray, k_consecutive: int = 3, theta: float = 0.0,
                  eps_rel: float = 1e-3, mode: str = "floored"):
    """Return (l_start, l_end, gamma). Raises if no run of k positive rates exists.
    mode: "floored" | "signed", see growth_rates."""
    g = growth_rates(dE, eps_rel, mode)
    n = len(dE)
    l_start = None
    for l in range(1, n - k_consecutive + 1):
        window = g[l:l + k_consecutive]
        if np.all(np.isfinite(window)) and np.all(window > theta):
            l_start = l
            break
    if l_start is None:
        raise RuntimeError(
            "No layer has k consecutive positive growth rates. Check that mu_truth "
            "is train-factual-only and that dE is not all-noise."
        )
    l_end = int(l_start + np.argmax(dE[l_start:]))
    return int(l_start), l_end, g


# ------------------------------------------------------------- statistics
def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0)
    return float((a.mean() - b.mean()) / s) if s > 0 else 0.0


def phase_stats(dE: np.ndarray, l_start: int, l_end: int) -> dict:
    from scipy import stats
    I = dE[:l_start]
    II = dE[l_start:l_end + 1]
    III = dE[l_end + 1:]
    out = {}
    for name, (x, y) in {
        "II_vs_I": (II, I),
        "III_vs_II": (III, II),
        "III_vs_I": (III, I),
    }.items():
        if len(x) < 2 or len(y) < 2:
            out[name] = {"cohens_d": None, "t": None, "p": None}
            continue
        t, p = stats.ttest_ind(x, y, equal_var=False)
        out[name] = {"cohens_d": cohens_d(x, y), "t": float(t), "p": float(p)}
    out["escalation_ratio"] = float(dE[l_end] / dE[l_start]) if dE[l_start] != 0 else None
    return out


def sample_level_stats(E, labels, l_start, l_end):
    """Effect sizes with SAMPLES as the unit, matching the paper's reported df.

    Table 12 of the paper gives df = 1798 for a 1,800-sample corpus, i.e. n1 = n2 = 900
    -- so their statistics are over samples, not over the 42 layers. `phase_stats`
    above uses layers as the unit (df ~ 30). Both are reported; they answer different
    questions and their p-values are not comparable.

    Here, for each phase, we average each sample's energy across that phase's layers
    and compare hallucination against factual samples.
    """
    from scipy import stats
    out = {}
    phases = {"I": slice(0, l_start),
              "II": slice(l_start, l_end + 1),
              "III": slice(l_end + 1, None)}
    for name, sl in phases.items():
        if E[:, sl].shape[1] == 0:
            continue
        h = E[labels == 1][:, sl].mean(1)
        f = E[labels == 0][:, sl].mean(1)
        if len(h) < 2 or len(f) < 2:
            continue
        t, p = stats.ttest_ind(h, f, equal_var=False)
        out[name] = {"cohens_d": cohens_d(h, f), "t": float(t), "p": float(p),
                     "df": int(len(h) + len(f) - 2), "n_hal": int(len(h)), "n_fact": int(len(f))}
    return out


def bootstrap_zone(per_sample_E: np.ndarray, labels: np.ndarray, n_iter: int = 1000,
                   frac: float = 0.8, k: int = 3, theta: float = 0.0, seed: int = 42,
                   eps_rel: float = 1e-3, mode: str = "floored"):
    """per_sample_E: [N, n_layers]. Returns IoU stats of the resampled zone vs baseline.

    Pass the SAME rows the reported zone was localised on (train split), so the
    baseline here equals the reported zone.
    """
    rng = np.random.default_rng(seed)
    N = len(labels)
    zf = lambda E_, y_: _zone_from(E_, y_, k, theta, eps_rel, mode)
    base = zf(per_sample_E, labels)
    hits = np.zeros(per_sample_E.shape[1])
    ious = []
    for _ in range(n_iter):
        idx = rng.choice(N, int(frac * N), replace=True)
        try:
            z = zf(per_sample_E[idx], labels[idx])
        except RuntimeError:
            continue
        a, b = set(range(*base)), set(range(*z))
        ious.append(len(a & b) / len(a | b))
        for l in range(*z):
            hits[l] += 1
    return {
        "baseline_zone": [base[0], base[1] - 1],
        "mean_iou": float(np.mean(ious)), "std_iou": float(np.std(ious)),
        "median_iou": float(np.median(ious)),
        "layer_stability": (hits / max(len(ious), 1)).tolist(),
    }


def _zone_from(E, labels, k, theta, eps_rel=1e-3, mode="floored"):
    dE = E[labels == 1].mean(0) - E[labels == 0].mean(0)
    s, e, _ = localize_zone(dE, k, theta, eps_rel, mode)
    return s, e + 1


# ------------------------------------------------- BSF features + layer ids
GPE_SPACES = ("block_norm", "coords")
ZONE_MODES = ("localize", "original", "paper", "fixed")
PAPER_ZONE = (23, 35)


@torch.no_grad()
def gpe_features(z: torch.Tensor, space: str = "block_norm") -> torch.Tensor:
    """z: [..., G, S] raw-unit BSF code -> [..., G] (block_norm) or [..., G*S] (coords)."""
    if space == "block_norm":
        return z.norm(dim=-1)
    if space == "coords":
        return z.reshape(*z.shape[:-2], z.shape[-2] * z.shape[-1])
    raise ValueError(f"gpe.space must be one of {GPE_SPACES}, got {space!r}")


def gpe_dim(space: str, n_blocks: int, block_size: int) -> int:
    return n_blocks if space == "block_norm" else n_blocks * block_size


def is_contiguous(layers) -> bool:
    layers = list(layers)
    return len(layers) > 0 and layers == list(range(layers[0], layers[0] + len(layers)))


def zone_indices(zone, layers):
    """Layer-id zone [a, b] -> column indices (i_start, i_end) of the trained layers inside it."""
    idx = [i for i, l in enumerate(layers) if zone[0] <= l <= zone[1]]
    if not idx:
        raise RuntimeError(f"zone L{zone[0]}-{zone[1]} contains no trained layer (have {list(layers)})")
    return idx[0], idx[-1]


def resolve_zone(mode: str, layers, localized=None, original=None, fixed=None):
    """Pick the zone Stage II uses. Returns (zone as layer ids [a, b], (i_start, i_end)).

    localize : the zone found on this run's dE (`localized` = column indices). Requires
               a CONTIGUOUS trained set STARTING AT L0: gamma_l compares consecutive
               layers (Eq. 4), which a gapped grid silently redefines, and on a grid that
               starts later gamma at the first column is undefined, so the zone could
               never start there and the stable phase would be missing.
    original : `original` = zone from <hallusae_root>/results/stage1.json (layer ids)
    paper    : L23-35
    fixed    : `fixed` = [a, b] from config stage1.fixed_zone
    For the last three the zone is clipped to trained layers by zone_indices.
    """
    layers = list(layers)
    if mode == "localize":
        if not is_contiguous(layers) or layers[0] != 0:
            raise RuntimeError(
                f"stage1.zone_mode=localize needs a contiguous set of trained layers starting "
                f"at L0, got {layers}. The k-consecutive growth-rate rule (Eq. 4) compares "
                "ADJACENT layers and needs the stable phase before the zone. Train the "
                "missing layers (09_train_bsf.py --layers all) or set stage1.zone_mode to "
                "original | paper | fixed.")
        if localized is None:
            raise ValueError("localize mode needs the localized (i_start, i_end)")
        i0, i1 = int(localized[0]), int(localized[1])
        return [layers[i0], layers[i1]], (i0, i1)
    if mode == "original":
        if original is None:
            raise FileNotFoundError("stage1.zone_mode=original but the original stage1.json "
                                    "was not found (check reuse.hallusae_root / HALLUSAE_ROOT)")
        zone = [int(original[0]), int(original[1])]
    elif mode == "paper":
        zone = list(PAPER_ZONE)
    elif mode == "fixed":
        if fixed is None:
            raise ValueError("stage1.zone_mode=fixed needs stage1.fixed_zone: [a, b]")
        zone = [int(fixed[0]), int(fixed[1])]
    else:
        raise ValueError(f"stage1.zone_mode must be one of {ZONE_MODES}, got {mode!r}")
    i0, i1 = zone_indices(zone, layers)
    return [layers[i0], layers[i1]], (i0, i1)
