"""Top-activating contexts per unit, and a search for a known circular feature.

Known answer: in several language models the weekdays (and the months) lie on a circle
in a 2-D subspace of the residual stream, in calendar order (Engels et al. 2024). The
search asks, for each featurizer: which units fire on those tokens, how many units it
takes, and whether the part of the reconstruction written by the selected units shows
the circle.

For unit u and a class set K (7 weekdays or 12 months), over the background tokens:
    precision = P(token in K | u fires)      recall = P(u fires | token in K)
    f1 of the two;  n_classes_covered = classes with class-recall >= 0.5
Selected units U:
    unit size > 1   the block with the best F1 (also reported: the union of the best 3)
    unit size 1     every unit with precision >= 0.5 and >= 20 firings on class tokens
    raw             all dimensions
These rules are not equal: a BSF gets one block, an SAE gets every selective unit. So
the result also holds a comparison at equal subspace size ("matched"): for a unit-size-1
featurizer, the best S' units by F1 against the best block of S' coordinates, and the
best 3 * S' units against the best 3 blocks, for every block size S' in the run.
Partial reconstruction r_t = sum_{g in U} z_{t,g} D_g (no bias). Class centroids m_c;
PCA of the centred centroids, top 2 axes; all points projected.
    adjacent_correct = angular neighbours (centroids sorted by atan2) that are also
                       neighbours in the calendar order; maximum = number of classes
    is_cyclic        = adjacent_correct equals the number of classes
    perm_p           = (number of label permutations with adjacent_correct >= observed + 1)
                       / (number of permutations + 1)
    radius_cv        = sd / mean of the centroid radii
    var_pc2          = share of the top-2 centroid variance on the second axis
No circle statistics are given if a class has no token on which the selected units write
(`missing_classes`), or if the centroids lie on one line (`collinear`: one scalar unit
cannot draw a circle, and on a line the permutation p-value is not valid).
"""
from __future__ import annotations

import numpy as np
import torch

from .featurizers import Featurizer

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
SETS = {"weekday": WEEKDAYS, "month": MONTHS}
TEMPLATES = {
    "weekday": ["The meeting was moved to {x}.", "We will see each other again on {x}.",
                "The shop is closed every {x}.", "Her flight leaves early on {x} morning.",
                "The report is due next {x}.", "It happened on a {x} in the spring.",
                "Today is {x}.", "He said that he would call on {x} evening."],
    "month": ["The festival takes place in {x}.", "She was born in {x} of that year.",
              "The contract ends at the end of {x}.", "Sales were highest in {x}.",
              "The trial begins in early {x}.", "They moved to the city last {x}.",
              "The month is {x}.", "The harvest usually starts in late {x}."],
}
MIN_PRECISION, MIN_CLASS_FIRINGS = 0.5, 20


# ------------------------------------------------------------------ top-k tracker
class TopK:
    """The k largest values of every unit over a stream, with their global positions."""

    def __init__(self, n_units: int, k: int, device="cpu"):
        self.val = torch.full((k, n_units), float("-inf"), device=device)
        self.pos = torch.full((k, n_units), -1, dtype=torch.long, device=device)

    def update(self, vals: torch.Tensor, base_index) -> None:
        """vals [n, n_units]; base_index: global position of row 0 (int) or of every row [n]."""
        n, k = len(vals), self.val.shape[0]
        if n == 0:
            return
        base = (torch.arange(n) + int(base_index) if isinstance(base_index, int)
                else torch.as_tensor(base_index)).to(self.val.device)
        v, i = vals.to(self.val.device).topk(min(k, n), dim=0)
        allv, allp = torch.cat([self.val, v]), torch.cat([self.pos, base[i]])
        self.val, j = allv.topk(k, dim=0)
        self.pos = allp.gather(0, j)


def render_context(tok, token_ids, pos: int, width: int = 12, ctx: int | None = None) -> str:
    """Text around flat position `pos`, the token itself in [[ ]]. With `ctx` the window
    stays inside the row (flat index = row * ctx + position)."""
    pos = int(pos)
    lo, hi = max(0, pos - width), min(len(token_ids), pos + 1 + width // 3)
    if ctx:
        row = pos // ctx
        lo, hi = max(lo, row * ctx), min(hi, (row + 1) * ctx)
    ids = [int(t) for t in token_ids[lo:hi]]
    k = pos - lo
    return f"{tok.decode(ids[:k])}[[{tok.decode(ids[k:k + 1])}]]{tok.decode(ids[k + 1:])}"


# ------------------------------------------------------------------ class tokens
def class_token_ids(tok, names) -> dict:
    """{token id: class index} for ' Name' and 'Name'. Multi-token spellings are dropped."""
    out = {}
    for c, name in enumerate(names):
        for text in (" " + name, name):
            ids = tok(text, add_special_tokens=False)["input_ids"]
            if len(ids) == 1:
                out[int(ids[0])] = c
    return out


def template_examples(tok, names, templates) -> list:
    """One row per (template, class): {ids [T] with BOS, pos, cls, template}. `pos` is the
    position of the class token. Templates where the name is not one token are skipped."""
    ids_of = class_token_ids(tok, names)
    out = []
    for ti, tpl in enumerate(templates):
        for c, name in enumerate(names):
            ids = tok(tpl.format(x=name), add_special_tokens=False)["input_ids"]
            hit = [i for i, t in enumerate(ids) if ids_of.get(int(t)) == c]
            if hit:
                out.append({"ids": torch.tensor([tok.bos_token_id] + list(ids), dtype=torch.long),
                            "pos": hit[0] + 1, "cls": c, "template": ti})
    return out


# ------------------------------------------------------------------ statistics
def selectivity(fire_class, fire_total, n_class) -> dict:
    """fire_class [n_units, C]: firings on tokens of each class; fire_total [n_units]:
    firings on all background tokens (class tokens included); n_class [C]: tokens per class."""
    fc = torch.as_tensor(fire_class, dtype=torch.float64)
    ft = torch.as_tensor(fire_total, dtype=torch.float64).to(fc.device)
    nc = torch.as_tensor(n_class, dtype=torch.float64).to(fc.device)
    hits = fc.sum(1)
    precision = hits / ft.clamp_min(1)
    recall = hits / nc.sum().clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    covered = ((fc / nc.clamp_min(1)) >= 0.5) & (nc > 0)
    return {"precision": precision, "recall": recall, "f1": f1,
            "n_classes_covered": covered.sum(1), "class_firings": hits}


def greedy_cover(fire, target: float = 0.9):
    """Number of units needed so that `target` of the tokens have at least one of them
    firing (greedy set cover). fire [n_tokens, n_units] bool. None if it cannot be reached."""
    fire = torch.as_tensor(fire).bool()
    n = fire.shape[0]
    if n == 0:
        return None
    covered = torch.zeros(n, dtype=torch.bool, device=fire.device)
    used = 0
    while covered.float().mean() < target:
        gain = (fire & ~covered[:, None]).sum(0)
        best = int(gain.argmax()) if gain.numel() else 0
        if gain.numel() == 0 or gain[best] == 0:
            return None
        covered |= fire[:, best]
        used += 1
    return used


def partial_recon(feat: Featurizer, z: torch.Tensor, units) -> torch.Tensor:
    """sum over `units` of z_g @ W_g: [n, d], no bias. z [n, n_units, S]."""
    units = torch.as_tensor(units, dtype=torch.long, device=z.device)
    W = feat.W_units.to(z.device)[units]
    return torch.einsum("nus,usd->nd", z[:, units], W)


def project_2d(points, labels, n_classes: int):
    """PCA of the class centroids. Returns (xy [n, 2], centroids [C, 2], var_top2).

    The axes are the top two principal axes of the centred centroids; every point is
    projected on them. var_top2 = share of the between-centroid variance they hold.
    A class without points gets a nan centroid.
    """
    X = np.asarray(points, dtype=np.float64)
    y = np.asarray(labels)
    present = [c for c in range(n_classes) if (y == c).any()]
    cent = np.stack([X[y == c].mean(0) for c in present])
    mid = cent.mean(0)
    _, s, vt = np.linalg.svd(cent - mid, full_matrices=False)
    axes = np.zeros((2, X.shape[1]))
    axes[:min(2, len(vt))] = vt[:2]
    var = s ** 2
    c2 = np.full((n_classes, 2), np.nan)
    c2[present] = (cent - mid) @ axes.T
    return (X - mid) @ axes.T, c2, float(var[:2].sum() / max(var.sum(), 1e-300))


def _adjacent(lbl: np.ndarray, C: int) -> int:
    d = (np.roll(lbl, -1) - lbl) % C
    return int(((d == 1) | (d == C - 1)).sum())


def circular_order(centroids, n_perm: int = 10000, seed: int = 0) -> dict:
    """centroids [C, 2] in the true (calendar) order. See the module docstring."""
    c = np.asarray(centroids, dtype=np.float64)
    C = len(c)
    c = c - c.mean(0)
    order = np.argsort(np.arctan2(c[:, 1], c[:, 0]))             # classes by angle
    obs = _adjacent(order, C)
    rng = np.random.default_rng(seed)
    null = np.array([_adjacent(rng.permutation(C), C) for _ in range(n_perm)])
    r = np.linalg.norm(c, axis=1)
    return {"adjacent_correct": obs, "n_classes": C, "is_cyclic": bool(obs == C),
            "perm_p": float(((null >= obs).sum() + 1) / (n_perm + 1)),     # never exactly 0
            "radius_cv": float(r.std() / r.mean()) if r.mean() > 0 else None,
            "angular_order": [int(i) for i in order]}


def _pr(X: np.ndarray):
    """Participation ratio of the (uncentred) second moment of the rows of X."""
    lam = np.linalg.svd(X, compute_uv=False) ** 2
    return float(lam.sum() ** 2 / (lam ** 2).sum()) if lam.sum() > 0 else None


COLLINEAR = 1e-10       # share of the top-2 centroid variance on the second axis (float32 codes
                        # of one unit give about 1e-16; a circle gives 0.5)


def _circ(R: np.ndarray, labels: np.ndarray, C: int, n_perm: int, seed: int) -> dict:
    """Circle statistics of the class centroids of R, or the reason there are none:
    {"missing_classes": [...]} if a class has no token, {"collinear": True, ...} if the
    centroids lie on one line (the output of a single scalar unit, or of units with one
    atom direction). On a line every angle is 0 or pi, the angular order is decided by
    rounding noise and index order, and the permutation null does not hold: by simulation
    P(perm_p <= 0.05) is 0.115 for 12 classes on a random line. No score is given.
    `var_pc2` = share of the top-2 centroid variance on the second axis (0.5 for a circle)."""
    present = sorted(set(labels.tolist()))
    if len(present) < C:
        return {"missing_classes": [c for c in range(C) if c not in present]}
    xy, cent, var = project_2d(R, labels, C)
    v = ((cent - cent.mean(0)) ** 2).sum(0)
    pc2 = float(v[1] / v.sum()) if v.sum() > 0 else 0.0
    if pc2 <= COLLINEAR:
        return {"var_top2": var, "var_pc2": pc2, "collinear": True}
    return {"var_top2": var, "var_pc2": pc2, **circular_order(cent, n_perm, seed)}


@torch.no_grad()
def known_answer(feat: Featurizer, X: torch.Tensor, labels, n_classes: int, fire_total=None,
                 chunk: int = 1024, top: int = 10, n_perm: int = 10000, seed: int = 0,
                 match_sizes=()) -> dict:
    """The search for one featurizer at one layer.

    X [n, d]: residuals at the class tokens; labels [n]: class index; fire_total
    [n_units]: firings of every unit on the background tokens (class tokens included;
    needed for precision, not used for raw). The background must be the token set the
    class tokens were taken from.

    match_sizes: block sizes S' of the block featurizers in the same run. For a
    unit-size-1 featurizer the result then also has, under "matched", the best S' units
    by F1 ("S4") and the best 3 * S' ("S4x3"), with the same statistics as a block. This
    is the comparison at EQUAL subspace size: one block of S' coordinates against the S'
    best single features, three blocks against the 3 * S' best. The default selection
    rules are not equal (one block against every selective unit).

    Returns the result dict and, under "_points", the 2-D projection for plotting
    (xy, norm) -- drop it before json.dump.
    """
    labels_t = torch.as_tensor(labels, dtype=torch.long)
    y = labels_t.numpy()
    C, n = int(n_classes), len(X)
    counts = np.bincount(y, minlength=C)
    out = {"n_class_tokens": int(n), "per_class_counts": counts.tolist()}
    if n == 0:
        return out
    enc = lambda i: feat.encode(X[i:i + chunk].float())
    if not feat.sparse:                                           # raw: every dimension
        R = torch.cat([(feat.decode(enc(i)) - feat.bias).double().cpu() for i in range(0, n, chunk)])
        R = R.numpy()
        out.update(selected_units="all", n_selected=feat.n_units, pr_out_selected=_pr(R),
                   circ=_circ(R, y, C, n_perm, seed))
        xy = project_2d(R, y, C)[0]
        out["_points"] = {"xy": xy, "norm": np.linalg.norm(R, axis=1)}
        return out
    if fire_total is None:
        raise ValueError("a sparse featurizer needs fire_total (firings on the background tokens)")
    onehot = torch.nn.functional.one_hot(labels_t, C).double()
    fire_class = None
    for i in range(0, n, chunk):
        act = (enc(i).norm(dim=-1) > 0).double()
        part = act.t() @ onehot[i:i + chunk].to(act.device)
        fire_class = part if fire_class is None else fire_class + part
    sel = selectivity(fire_class, fire_total, counts)
    rank = sel["f1"].argsort(descending=True)
    rank = rank[sel["f1"][rank] > 0]                              # units that fire on a class token
    order = rank[:top]
    out["top_units"] = [{"unit": int(u), "precision": float(sel["precision"][u]),
                         "recall": float(sel["recall"][u]), "f1": float(sel["f1"][u]),
                         "n_classes_covered": int(sel["n_classes_covered"][u])} for u in order]
    selective = ((sel["precision"] >= MIN_PRECISION)
                 & (sel["class_firings"] >= MIN_CLASS_FIRINGS)).nonzero().flatten()
    out["n_selective_units"] = int(len(selective))
    choices = {"selected": rank[:1] if feat.unit_size > 1 else selective}
    if feat.unit_size > 1:
        choices["top3"] = rank[:3]
    else:
        for S in sorted({int(s) for s in match_sizes if int(s) > 1}):
            choices[f"matched:S{S}"] = rank[:S]
            choices[f"matched:S{S}x3"] = rank[:3 * S]
    fire_sel, recon = [], {k: [] for k in choices}
    for i in range(0, n, chunk):
        z = enc(i)
        fire_sel.append((z[:, selective.to(z.device)].norm(dim=-1) > 0).cpu())
        for k, units in choices.items():
            if len(units):
                recon[k].append(partial_recon(feat, z, units).double().cpu())
    out["cover90_units"] = greedy_cover(torch.cat(fire_sel), 0.9) if len(selective) else None
    for k, units in choices.items():
        r = {"selected_units": [int(u) for u in units], "n_tokens_written": 0,
             "pr_out_selected": None, "circ": None}
        keep = np.zeros(n, dtype=bool)
        if len(units):
            R = torch.cat(recon[k]).numpy()
            keep = np.linalg.norm(R, axis=1) > 0                  # tokens the units wrote on
            r["n_tokens_written"] = int(keep.sum())
            if keep.any():
                r["pr_out_selected"] = _pr(R[keep])
                r["circ"] = _circ(R[keep], y[keep], C, n_perm, seed)
        if k.startswith("matched:"):
            out.setdefault("matched", {})[k.split(":", 1)[1]] = r
            continue
        sfx = "" if k == "selected" else "_" + k
        out.update({name + sfx: v for name, v in r.items()})
        if k == "selected" and len(units):
            full = np.full((n, 2), np.nan)
            if keep.any():
                full[keep] = project_2d(R[keep], y[keep], C)[0]
            out["_points"] = {"xy": full, "norm": np.linalg.norm(R, axis=1)}
    return out
