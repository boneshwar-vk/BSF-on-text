"""Held-out generic text for evaluating featurizers.

The trainer reads one fixed text stream from its start: first the held-out slice
(`eval_rows` rows), then the training rows. "Held-out" here means rows of the SAME
stream that lie after every row any of the compared BSFs pulled from it.

How many rows a run pulled is not a function of its token budget alone: every resume
refills the shuffle buffer from fresh rows, so an interrupted run reads further. The
trainer therefore records the count (`rows_consumed`, across resumes) per layer, in the
manifest and in eval.json. `min_skip_rows` uses

    recorded runs:  max over layers of (eval_rows + rows_consumed)      + 2 * seqs_per_forward
    old runs with no record:
                    ceil((tokens_per_layer + MARGIN * buffer_tokens + eval_tokens) / (ctx - 1))
                                                                         + 2 * seqs_per_forward

with MARGIN = `resume_margin_buffers` (default 64 buffers: each resume wastes at most
one buffer, so this covers about 64 resumes), and a warning that names the run. Skipping
is tokenise-only, so a generous margin is cheap. The second rule is still an estimate,
not a guarantee: for a run that was resumed more often, or trained with another buffer
or corpus, give --skip-rows. Scripts 10 to 12 write `skip_rows`, `skip_rows_estimated`
and `skip_rows_estimated_for` into their results, so an estimated bound stays visible.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Iterator, List

import torch

from . import bsf_train
from .config import ARTIFACTS

RESUME_MARGIN_BUFFERS = 64


def _recorded_rows(entry: dict):
    """eval_rows + rows_consumed of one manifest layer entry, or None if not recorded.
    Runs finalised before the manifest carried the count have it in eval.json."""
    rc, er = entry.get("rows_consumed"), entry.get("eval_rows")
    if rc is None and entry.get("_abs_dir"):
        ev = Path(entry["_abs_dir"]) / "eval.json"
        if ev.exists():
            d = json.loads(ev.read_text())
            rc, er = d.get("rows_consumed"), d.get("eval_rows", er)
    return None if rc is None else (int(rc), None if er is None else int(er))


def min_skip_rows(manifests: List[dict], tcfg, ctx: int | None = None,
                  margin_buffers: int = RESUME_MARGIN_BUFFERS, warn=print,
                  estimated: list | None = None) -> int:
    """Rows of `ctx` tokens to skip so that no listed BSF has seen what follows.

    See the module docstring for the rule. Each manifest is counted in rows of its own
    context length; the result is the maximum, converted to rows of `ctx` (default
    bsf.train.ctx) if the two differ. The names of the runs whose bound is an estimate
    (no recorded rows) are appended to `estimated` if a list is given.
    """
    ctx = int(ctx or tcfg.ctx)
    spf = int(getattr(tcfg, "seqs_per_forward", 8))
    need = 0
    for m in manifests:
        td = m.get("train_data", {})
        ctx_m = int(td.get("ctx", tcfg.ctx))
        eval_rows = max(1, math.ceil(int(tcfg.eval_tokens) / (ctx_m - 1)))
        entries = [e for e in m.get("layers", {}).values() if isinstance(e, dict)]
        recorded = [_recorded_rows(e) for e in entries]
        rows = 0
        for r in recorded:
            if r is not None:
                rows = max(rows, r[0] + (eval_rows if r[1] is None else r[1]))
        if not entries or any(r is None for r in recorded):
            tokens = (int(td.get("tokens_per_layer", 0)) + int(margin_buffers) * int(tcfg.buffer_tokens)
                      + int(tcfg.eval_tokens))
            rows = max(rows, math.ceil(tokens / (ctx_m - 1)))
            if estimated is not None:
                estimated.append(str(m.get("run_name", "?")))
            warn(f"WARNING: run {m.get('run_name', '?')!r} did not record how many rows it read "
                 f"(rows_consumed). Assuming its token budget plus {margin_buffers} shuffle buffers. "
                 "If it was resumed more often than that, set --skip-rows by hand.")
        rows += 2 * spf
        need = max(need, rows if ctx_m == ctx else math.ceil(rows * (ctx_m - 1) / (ctx - 1)))
    return need


def resolve_skip_rows(arg, manifests: List[dict], cfg, ctx: int) -> dict:
    """--skip-rows: an integer is taken as given; 'auto' (or None, with eval.text.skip_rows
    = auto) computes the bound from the manifests.

    Returns {"skip_rows": int, "skip_rows_estimated": bool, "skip_rows_estimated_for":
    [run names]}, to be written into the results: `estimated` means that at least one
    run had no record of the rows it read and the margin rule was used for it.
    """
    text = cfg.eval.text
    skip = str(arg if arg is not None else getattr(text, "skip_rows", "auto"))
    if skip != "auto":
        return {"skip_rows": int(skip), "skip_rows_estimated": False, "skip_rows_estimated_for": []}
    margin = getattr(text, "resume_margin_buffers", None)
    names: list = []
    n = min_skip_rows(manifests, cfg.bsf.train, ctx,
                      RESUME_MARGIN_BUFFERS if margin is None else int(margin), estimated=names)
    return {"skip_rows": n, "skip_rows_estimated": bool(names), "skip_rows_estimated_for": names}


def heldout_rows(tok, tcfg, n_tokens: int, skip_rows: int, ctx: int | None = None,
                 cache_dir=None) -> List[torch.Tensor]:
    """Packed [BOS] + (ctx-1)-token rows that come AFTER `skip_rows` rows of the stream.

    Uses bsf_train.text_stream / packed_rows, so the corpus guard (no evaluation
    datasets) and the packing are the trainer's.

    Cache: <cache_dir>/heldout_rows_<hash>.pt (default: artifacts/), keyed by the stream,
    the context length, the tokenizer and `skip_rows`, NOT by the number of rows. A call
    that needs no more rows than the file holds reads its first rows (scripts 10, 11 and
    12 share one skip: the stream is tokenised once, by the first of them that asks for
    the most). A call that needs more re-reads the stream and replaces the file with the
    longer one; the rows are a prefix of each other either way. cache_dir=False disables it.
    """
    ctx = int(ctx or tcfg.ctx)
    n_rows = max(1, math.ceil(int(n_tokens) / (ctx - 1)))
    key = "|".join(str(x) for x in (
        tcfg.dataset, getattr(tcfg, "dataset_config", None), getattr(tcfg, "split", "train"),
        getattr(tcfg, "text_field", "text"), ctx, int(skip_rows),
        getattr(tok, "name_or_path", type(tok).__name__)))
    path = None
    if cache_dir is not False:
        path = Path(cache_dir or ARTIFACTS) / f"heldout_rows_{hashlib.sha256(key.encode()).hexdigest()[:16]}.pt"
        if path.exists():
            have = torch.load(path, weights_only=True)
            if len(have) >= n_rows:
                return list(have[:n_rows])
    rows = bsf_train.packed_rows(tok, bsf_train.text_stream(tcfg), ctx)
    for _ in range(int(skip_rows)):
        next(rows)
    out = [next(rows) for _ in range(n_rows)]
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(torch.stack(out), tmp)
        tmp.replace(path)
    return out


def iter_acts(gemma, rows: List[torch.Tensor], layers: List[int], batch_rows: int = 8
              ) -> Iterator[tuple]:
    """Yields (ids [B, T], valid mask [B, T], {layer: acts [n_valid, d]}).

    Same hooks and the same BOS/pad rule as training (bsf_train.harvest / valid_mask);
    the forward stops after the deepest requested layer.
    """
    tok = gemma.tok
    for i in range(0, len(rows), batch_rows):
        ids = torch.stack(rows[i:i + batch_rows]).to(gemma.device)
        acts = bsf_train.harvest(gemma.model, ids, list(layers))
        m = bsf_train.valid_mask(ids, tok.bos_token_id, tok.pad_token_id)
        yield ids, m, {l: acts[l][m] for l in layers}


def harvest_tokens(gemma, rows: List[torch.Tensor], layer: int, n_tokens: int,
                   dtype=torch.bfloat16, batch_rows: int = 8):
    """The first n_tokens valid positions of `rows` at one layer, in host RAM.

    Returns (acts [n, d] on CPU, token ids [n], flat index [n] = row * ctx + position).
    """
    n_tokens = int(n_tokens)
    acts = None                                   # preallocated: no second copy of ~7 GB
    toks, flat = [], []
    got, row0 = 0, 0
    for ids, m, a in iter_acts(gemma, rows, [layer], batch_rows):
        x = a[layer]
        if acts is None:
            acts = torch.empty(n_tokens, x.shape[1], dtype=dtype)
        T = ids.shape[1]
        pos = (torch.arange(ids.numel(), device=ids.device).view_as(ids) + row0 * T)[m]
        k = min(len(x), n_tokens - got)
        acts[got:got + k] = x[:k].to(dtype).cpu()
        toks.append(ids[m][:k].cpu())
        flat.append(pos[:k].cpu())
        got += k
        row0 += ids.shape[0]
        if got >= n_tokens:
            break
    if acts is None:
        raise RuntimeError("no rows to harvest")
    return acts[:got], torch.cat(toks), torch.cat(flat)
