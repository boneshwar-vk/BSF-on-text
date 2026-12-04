"""Stage II — Contrastive Direct Logit Attribution.

    A_i^(t) = (s_i * w_dec^i)^T W_U[:, t]
    C_i     = s_i * (w_dec^i)^T ( W_U[:, t_wrong] - W_U[:, t_correct] )

w_dec^i is row i of W_dec (3584-d); s_i is a scalar activation; W_U[:, t] is
lm_head.weight[t]. So with dv = W_U[t_wrong] - W_U[t_correct]:

    C = s * (W_dec @ dv)          # elementwise, [131072]

BSF (bsf_text): a feature is a BLOCK g of S coordinates with code z_g in raw
units and atoms D_g = W_dec_blocks[g] ([S, d]). The decoder is linear, so

    P   = einsum('gsd,d->gs', W_dec_blocks, dv)      # [G, S]
    C_g = (z_g * P_g).sum(-1)                        # [G]
    sum_g C_g = (x_hat - mu) . dv                    # exact; mu.dv is a bias, not attributed

With S=1 this is exactly `cdla_scores` (tested). Ranking is over (layer, block).

Two variants are computed:
  raw       : literal Eq. 7-8, exactly what the paper writes.
  ln_folded : dv scaled by Gemma's final RMSNorm gain (1 + norm.weight).
              Mechanistically correct; RMSNorm sits between resid and lm_head.
Report both and the Spearman correlation between the rankings.

C-DLA is defined only for HALLUCINATION samples (a factual sample has no t_wrong).
Feature selection therefore ranks by mean C over hallucination TRAIN samples only.
"""
from __future__ import annotations
import numpy as np
import torch


# ------------------------------------------------------------ token choice
def divergence_index(gen_ids, correct_ids) -> int:
    """First position where the model's own generation departs from the gold answer.

    This is the token whose logit actually flips the answer, which is the
    contrastive intent of Eq. 8. Falls back to 0 if they differ immediately or
    if one is a prefix of the other.
    """
    n = min(len(gen_ids), len(correct_ids))
    for j in range(n):
        if int(gen_ids[j]) != int(correct_ids[j]):
            return j
    return 0 if n == 0 else min(n, len(gen_ids) - 1)


def pick_tokens(gen_ids, correct_ids, rule: str = "divergence"):
    """Return (pos, t_wrong, t_correct). pos indexes the ANSWER token axis."""
    if len(gen_ids) == 0:
        raise ValueError("empty generation")
    if len(correct_ids) == 0:
        return 0, int(gen_ids[0]), int(gen_ids[0])
    if rule == "first":
        j = 0
    elif rule == "last":
        j = min(len(gen_ids), len(correct_ids)) - 1
        j = max(j, 0)
    else:
        j = divergence_index(gen_ids, correct_ids)
    j_w = min(j, len(gen_ids) - 1)
    j_c = min(j, len(correct_ids) - 1)
    return j_w, int(gen_ids[j_w]), int(correct_ids[j_c])


# ------------------------------------------------------------- attribution
@torch.no_grad()
def cdla_scores(s: torch.Tensor, W_dec: torch.Tensor, dv: torch.Tensor) -> torch.Tensor:
    """s:[d_sae] W_dec:[d_sae,d_model] dv:[d_model] -> C:[d_sae]"""
    return s * (W_dec @ dv)


@torch.no_grad()
def block_readout(W_dec_blocks: torch.Tensor, dv: torch.Tensor) -> torch.Tensor:
    """W_dec_blocks:[G,S,d] dv:[d] -> P:[G,S], the contrast read out in each block's coordinates."""
    return torch.einsum("gsd,d->gs", W_dec_blocks, dv)


@torch.no_grad()
def cdla_block_scores(z: torch.Tensor, W_dec_blocks: torch.Tensor, dv: torch.Tensor) -> torch.Tensor:
    """z:[G,S] raw-unit code -> C:[G], C_g = z_g . (D_g dv). Signed: no norm before attribution."""
    return (z * block_readout(W_dec_blocks, dv)).sum(-1)


def null_contrast_vector(W_U: torch.Tensor, rng: np.random.Generator,
                         ln_gain: torch.Tensor | None = None) -> torch.Tensor:
    """dv for a RANDOM token pair: the null for the concentration diagnostic."""
    a, b = rng.choice(W_U.shape[0], 2, replace=False)
    return contrast_vector(W_U, int(a), int(b), ln_gain)


def contrast_vector(W_U: torch.Tensor, t_wrong: int, t_correct: int,
                    ln_gain: torch.Tensor | None = None) -> torch.Tensor:
    dv = W_U[t_wrong] - W_U[t_correct]
    if ln_gain is not None:
        dv = dv * ln_gain
    return dv


class CDLAAccumulator:
    """Streaming mean of |C| per (layer, feature). Never stores per-sample 131k vectors."""

    def __init__(self, layers, d_sae: int, device="cuda:0"):
        self.layers = list(layers)
        self.sum = {l: torch.zeros(d_sae, dtype=torch.float64, device=device) for l in self.layers}
        self.signed = {l: torch.zeros(d_sae, dtype=torch.float64, device=device) for l in self.layers}
        self.n = {l: 0 for l in self.layers}

    def update(self, layer: int, C: torch.Tensor) -> None:
        self.sum[layer] += C.abs().double()
        self.signed[layer] += C.double()
        self.n[layer] += 1

    def mean_abs(self, layer: int) -> torch.Tensor:
        return (self.sum[layer] / max(self.n[layer], 1)).float()

    def mean_signed(self, layer: int) -> torch.Tensor:
        return (self.signed[layer] / max(self.n[layer], 1)).float()

    def top_k_pooled(self, k: int = 100, block_size: int = 1):
        """Pool all (layer, block) candidates and take the global top-k by mean |C|.

        The probe input is k blocks (paper Table 16: 100), so selection is over the
        POOLED n_layers x G candidate set, not a per-layer stack. Each winner is a
        (layer, block) pair, named L{layer}-B{block}.
        """
        widths = {self.sum[l].numel() for l in self.layers}
        if len(widths) != 1:
            raise ValueError(f"layers have different block counts {sorted(widths)}; "
                             "pooled indexing (i % G) needs one G for every layer")
        cat, tags = [], []
        for l in self.layers:
            m = self.mean_abs(l)
            cat.append(m)
            tags.append(torch.full_like(m, float(l)))
        cat = torch.cat(cat)
        tags = torch.cat(tags).long()
        d = widths.pop()
        vals, idx = torch.topk(cat, k)
        out = []
        for v, i in zip(vals.cpu(), idx.cpu()):
            l, g = int(tags[i]), int(i % d)
            out.append({"layer": l, "block": g, "block_size": int(block_size),
                        "mean_abs_C": float(v), "mean_signed_C": float(self.mean_signed(l)[g])})
        return out

    def all_scores(self) -> np.ndarray:
        return torch.cat([self.mean_abs(l) for l in self.layers]).cpu().numpy()


# ---------------------------------------------------------- concentration
def gini(x: np.ndarray) -> float:
    """G = sum_i sum_j |x_i - x_j| / (2 n^2 xbar), computed in O(n log n)."""
    x = np.sort(np.abs(np.asarray(x, dtype=np.float64)))
    n = x.size
    if n == 0 or x.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2 * idx - n - 1).dot(x) / (n * x.sum()))


def _shares(s: np.ndarray) -> dict:
    s = np.sort(np.abs(s))[::-1]
    tot = s.sum()
    n = s.size
    frac = lambda p: float(s[: max(1, int(n * p))].sum() / tot) if tot > 0 else 0.0
    return {
        "gini": gini(s),
        "top_0.1pct_share": frac(0.001),
        "top_1pct_share": frac(0.01),
        "top_10pct_share": frac(0.10),
        "n_features": int(n),
    }


def concentration(scores: np.ndarray) -> dict:
    """Concentration over features that are EVER ACTIVE (nonzero mean |C|).

    Over all (layer, feature) pairs, SAE sparsity leaves almost every score exactly
    0, so Gini ~ 1 and top-10% share = 100% regardless of what C-DLA does. The
    all-pairs numbers are kept under `all_features_incl_inactive` for transparency.
    """
    a = np.abs(np.asarray(scores, dtype=np.float64))
    out = _shares(a[a > 0])
    out["n_features_total"] = int(a.size)
    out["all_features_incl_inactive"] = _shares(a)
    out["unit"] = "block"                    # bsf_text: a 'feature' is a BSF block
    return out
