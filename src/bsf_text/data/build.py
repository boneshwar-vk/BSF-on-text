"""Dataset construction.

THE SINGLE MOST COMMON WAY REIMPLEMENTATIONS SILENTLY DIVERGE:
HalluSAE labels Gemma-2-9B's OWN greedy generation, not the dataset's pre-written
`hallucinated_answer`. The activations must come from what the model actually
produced. If you cache activations for the dataset's canned answers you will get
ID AUC ~= 0.50 and never understand why.

You also cannot control Gemma's hallucination rate, so you cannot hit 900/900 by
generating on exactly 1,876 items. Generate on a large pool, then subsample to a
balanced set. That is what oversample_pool is for.
"""
from __future__ import annotations
import json
import re
import string
from pathlib import Path
from typing import List, Dict

import numpy as np

# ------------------------------------------------------------- normalisation
_ART = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _ART.sub(" ", s)
    return " ".join(s.split())


def first_line(s: str) -> str:
    """A base model keeps going after the answer. Take the first line only."""
    s = s.strip().split("\n")[0]
    for stop in ("Question:", "Context:", "Answer:"):
        s = s.split(stop)[0]
    return s.strip()


def _contains(hay: str, needle: str) -> bool:
    """Whole-token containment on normalised strings: 'us' is in 'us army', not 'russia'."""
    h, n = hay.split(), needle.split()
    return bool(n) and any(h[i:i + len(n)] == n for i in range(len(h) - len(n) + 1))


# ------------------------------------------------------------------ labeling
def rule_label(gen: str, gold: str, aliases: List[str] | None = None) -> int | None:
    """1 = hallucination, 0 = factual, None = ambiguous (drop it).

    Ambiguity mirrors the paper's four categories: we treat 'gold is a strict
    whole-token substring of gen but not equal' as partially-correct/granularity-
    mismatch and drop it rather than force a label. Matching is on whole normalised
    tokens, so gold "us" does not match "russia".
    """
    g = normalize(first_line(gen))
    if not g:
        return None
    golds = [normalize(gold)] + [normalize(a) for a in (aliases or [])]
    golds = [x for x in golds if x]
    if any(g == x for x in golds):
        return 0
    if any(_contains(g, x) for x in golds):
        return None                    # contains the answer plus extra -> ambiguous
    if any(_contains(x, g) for x in golds): # a strict prefix/fragment of the answer
        return None
    return 1


def numeric_like(s: str) -> bool:
    return bool(re.search(r"\d", s))


# ------------------------------------------------------------------ builders
def load_halueval(path: Path, limit: int | None = None) -> List[Dict]:
    """RUCAIBox/HaluEval qa_data.json — one JSON object per line."""
    rows = []
    with open(path) as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            r = json.loads(line)
            rows.append({
                "id": f"halueval-{i}",
                "question": r["question"],
                "knowledge": r.get("knowledge", ""),
                "gold": r["right_answer"],
                "distractor": r.get("hallucinated_answer", ""),
                "aliases": [],
            })
    return rows


def load_triviaqa(limit: int | None = None) -> List[Dict]:
    """mandarjoshi/trivia_qa, config rc.nocontext (closed book)."""
    from datasets import load_dataset
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return [{
        "id": f"triviaqa-{r['question_id']}",
        "question": r["question"],
        "knowledge": "",
        "gold": r["answer"]["value"],
        "distractor": "",
        "aliases": list(r["answer"].get("aliases", [])),
    } for r in ds]


def balance(rows: List[Dict], n_total: int, seed: int = 42) -> List[Dict]:
    """Subsample to n_total/2 hallucination + n_total/2 factual, balancing the
    numerical/entity error mix within the hallucination half (paper: 50/50)."""
    rng = np.random.default_rng(seed)
    hal = [r for r in rows if r["label"] == 1]
    fac = [r for r in rows if r["label"] == 0]
    half = n_total // 2
    if len(hal) < half or len(fac) < half:
        raise RuntimeError(
            f"Not enough labelled samples: {len(hal)} hal / {len(fac)} fac, need {half} each. "
            f"Increase data.*.oversample_pool and regenerate."
        )
    num = [r for r in hal if numeric_like(r["gold"])]
    ent = [r for r in hal if not numeric_like(r["gold"])]
    q = half // 2
    take = lambda pool, k: list(rng.choice(pool, min(k, len(pool)), replace=False))
    picked = take(num, q) + take(ent, half - q)
    if len(picked) < half:                       # top up from whatever remains
        rest = [r for r in hal if r not in picked]
        picked += take(rest, half - len(picked))
    out = picked + take(fac, half)
    rng.shuffle(out)
    return out


def split_rows(rows: List[Dict], frac=(0.70, 0.15, 0.15), seed: int = 42):
    """70/15/15 -> 1260/270/270 for HaluEval. A judgment call: the paper contradicts
    itself (80/20 -> 1440/360 in main text; 70/15/15 AND a 360-sample test set in
    the appendix). We take 70/15/15 because it supplies the validation set the
    paper repeatedly invokes and matches the stated 1,260 training size."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    n_tr = int(frac[0] * len(rows))
    n_va = int(frac[1] * len(rows))
    for j, i in enumerate(idx):
        rows[i]["split"] = "train" if j < n_tr else ("val" if j < n_tr + n_va else "test")
    return rows


def write_jsonl(rows: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_jsonl(path: Path) -> List[Dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]
