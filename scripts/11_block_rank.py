#!/usr/bin/env python
"""Effective dimension of every block, with controls (needs Gemma, GPU).

    python scripts/11_block_rank.py --featurizer topk:bsf:results/manifests/b_topk_s1.json \
        --featurizer bsf4:bsf:results/manifests/b_bsf_s4.json --layers 23,30,35 \
        --tokens 1e6 --control-from topk

For each layer: 1M held-out tokens are harvested once into host RAM (bf16, about 7 GB).
The dictionaries are then loaded one at a time: a block featurizer with its untrained
copy, or the control featurizer. Gemma and two dictionaries are the most the GPU holds.
Every featurizer with unit size > 1 gets, per block, the statistics defined in
bsf_text/block_rank.py: participation ratio and stable rank in the output metric, the
code-space ratio, the whitened line index and the presence. The summary gives the shares
frac_multi_dim (pr_out > --multi-dim-threshold, default 1.5), frac_continuous (also
line_index < 0.2), frac_bundled (line_index > 0.8) and frac_present_continuous
(continuous and presence > 0.5).

Controls, all through the same pipeline:
    untrained_<name>             a BSF of the same shape and initialisation, NOT trained
    From the S=1 featurizer --control-from, for each block size S in the run:
    random_sparse_S<S>           random groups of alive units, gated codes
    coactive_sparse_S<S>         greedy Jaccard groups among the --control-top most frequent
                                 units, gated codes
    random_dense_S<S>, coactive_dense_S<S>   the same groups with the UN-GATED encoder
                                 output of every member: the like-for-like controls

WHAT THIS SCRIPT CAN SHOW. It describes blocks. It cannot, alone, show that a BSF found
multi-dimensional features. frac_continuous is high for an untrained BSF and for the
dense controls, and the sparse controls read "bundled" by construction. On synthetic
data with a known answer (scripts/16_toy_calibration.py) frac_continuous is wrong in
every setting; frac_present_continuous equals the true share of blocks that hold a
planted circle only at block size 2 and with little superposition, and misses the
circles at block size 4. Read a BSF against its untrained twin and the dense controls,
and take the evidence for a manifold from the known-answer search (script 12).

Writes to --out (default results/block_rank):
    block_rank_<name>_L<l>.npz   per-block arrays (n, pr_out, sr_out, pr_code, ..., line_index,
                                 line_dim = whitened dimension, presence), every block, unfiltered
    block_rank.json              {name: {layer: {statistic: summary, "shares": {...}}}}, with
                                 "role" (featurizer, untrained or the control kind) and "reading"
    block_rank.csv               featurizer,role,layer,S,stat,n_used,mean,q05,q25,q50,q75,q95
                                 (the shares are rows too: value in `mean`)
    block_rank_hist.png          histogram of pr_out per featurizer and control (dashed line:
                                 the multi-dimensional threshold)
"""
import argparse
import csv
import json

import numpy as np
import torch

from bsf_text.block_rank import (LINE_BUNDLED, LINE_CONTINUOUS, MULTI_DIM_THRESHOLD, PRESENCE_MIN,
                                 PRESENCE_RADIUS, SHARES, STATS, Lazy, analyse_layer, summarize_units)
from bsf_text.bsf import load_manifest, resolve_path
from bsf_text.config import load_config
from bsf_text.evaltext import harvest_tokens, heldout_rows, resolve_skip_rows
from bsf_text.featurizers import load_featurizer, parse_specs, spec_layers, spec_unit_size
from bsf_text.seeds import seed_everything

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--featurizer", action="append", required=True, metavar="NAME:KIND[:ARG][,k=v]")
p.add_argument("--layers", default=None)
p.add_argument("--tokens", type=float, default=1e6)
p.add_argument("--min-count", type=int, default=100, help="blocks active on fewer tokens are excluded")
p.add_argument("--control-from", default=None, help="NAME of an S=1 featurizer to build controls from")
p.add_argument("--control-top", type=int, default=4096)
p.add_argument("--multi-dim-threshold", type=float, default=MULTI_DIM_THRESHOLD,
               help="a block is multi-dimensional if pr_out is above this; the line index is "
                    "summarised over those blocks only")
p.add_argument("--no-untrained", action="store_true", help="skip the untrained_<name> controls")
p.add_argument("--skip-rows", default=None, help="auto | INT (default: eval.text.skip_rows)")
p.add_argument("--seed", type=int, default=None,
               help="random groups and the untrained controls (default: the config seed)")
p.add_argument("--out", default="results/block_rank")
p.add_argument("--device", default=None)
a = p.parse_args()

cfg = load_config(a.config)
seed = cfg.seed if a.seed is None else a.seed
seed_everything(seed)
ev, t = cfg.eval, cfg.bsf.train
specs = [s for s in parse_specs(a.featurizer) if s.kind != "raw"]      # raw has no blocks
if a.control_from and a.control_from not in [s.name for s in specs]:
    raise SystemExit(f"--control-from {a.control_from!r} is not one of the featurizers")
layers = [int(x) for x in a.layers.split(",")] if a.layers else list(ev.layers)
ctx = int(ev.text.ctx or t.ctx)
skip = resolve_skip_rows(a.skip_rows, [load_manifest(s.arg) for s in specs if s.kind == "bsf"],
                         cfg, ctx)                              # skip_rows, and whether estimated
skip_rows = skip["skip_rows"]
dev = a.device or cfg.bsf.device
out = resolve_path(a.out)
out.mkdir(parents=True, exist_ok=True)

from bsf_text.model import load_gemma
from bsf_text.runtime import preflight

preflight(cfg.runtime.min_free_gb, 0)
g = load_gemma(cfg)
g.model.requires_grad_(False)
rows = heldout_rows(g.tok, t, int(a.tokens), skip_rows, ctx)

READING = ("Descriptions of blocks, not evidence of manifolds. frac_continuous is also high for "
           "untrained_* and *_dense_*; *_sparse_* read bundled by construction. Compare a "
           "featurizer with its untrained twin and the dense controls. On synthetic data with a "
           "known answer (scripts/16_toy_calibration.py) frac_continuous is wrong in every setting "
           "and frac_present_continuous is right only at block size 2 with little superposition.")


def role_of(name: str, feat_names) -> str:
    if name in feat_names:
        return "featurizer"
    return "untrained" if name.startswith("untrained_") else name.rsplit("_S", 1)[0]


summary, table, hists = {}, [], {}
for layer in layers:
    acts, _, _ = harvest_tokens(g, rows, layer, int(a.tokens),
                                batch_rows=int(ev.text.seqs_per_forward))
    print(f"L{layer}: {len(acts):,} tokens")
    # The activations are in host RAM, so nothing needs every dictionary on the GPU: each
    # block featurizer (with its untrained copy) and the control are loaded in turn.
    feats = [Lazy(s.name, spec_unit_size(s),
                  lambda s=s: load_featurizer(s, layer, dev, need_decoder=True,
                                              verify=cfg.bsf.verify_sha256, cfg=cfg))
             for s in specs if layer in spec_layers(s, cfg.activations.n_layers)]
    ctrl = next((f for f in feats if f.name == a.control_from), None)
    sizes = {}
    res = analyse_layer(feats, acts, ctrl, a.control_top, a.min_count, seed,
                        untrained=not a.no_untrained, sizes=sizes)
    names = {f.name for f in feats}
    for name, r in res.items():
        S, role = sizes[name], role_of(name, names)
        np.savez(out / f"block_rank_{name}_L{layer}.npz",
                 **{k: v.cpu().numpy() for k, v in r.items()})
        s = summary.setdefault(name, {})[str(layer)] = summarize_units(r, a.multi_dim_threshold)
        s["unit_size"], s["role"] = S, role
        for k in STATS:                 # line_index, line_dim: multi-dimensional blocks only
            table.append({"featurizer": name, "role": role, "layer": layer, "S": S, "stat": k,
                          **{c: s[k][c] for c in ("n_used", "mean", "q05", "q25", "q50", "q75", "q95")}})
        sh = s["shares"]
        for k in SHARES:                # a share of the blocks with enough samples, in `mean`
            table.append({"featurizer": name, "role": role, "layer": layer, "S": S, "stat": k,
                          "n_used": sh["n_enough"], "mean": sh[k]})
        hists.setdefault(layer, {})[name] = r["pr_out"].cpu().numpy()
        fmt = lambda v: "-" if v is None else f"{v:.3f}"
        print(f"  {name:24s} S={S} used {sh['n_enough']}/{s['pr_out']['n_units']}  "
              f"pr_out median {fmt(s['pr_out']['q50'])}  multi-dim {fmt(sh['frac_multi_dim'])}  "
              f"continuous {fmt(sh['frac_continuous'])}  bundled {fmt(sh['frac_bundled'])}  "
              f"present and continuous {fmt(sh['frac_present_continuous'])}  (line_index median "
              f"over {sh['n_multi_dim']} multi-dim blocks: {fmt(s['line_index']['q50'])})")
    del acts

(out / "block_rank.json").write_text(json.dumps(
    {"tokens": int(a.tokens), "min_count": a.min_count, "control_from": a.control_from,
     "control_top": a.control_top, "seed": seed, **skip,
     "multi_dim_threshold": a.multi_dim_threshold, "untrained_controls": not a.no_untrained,
     "reading": READING,
     "definitions": {"multi_dim": f"pr_out > {a.multi_dim_threshold:g}",
                     "continuous": f"multi_dim and line_index < {LINE_CONTINUOUS:g}",
                     "bundled": f"multi_dim and line_index > {LINE_BUNDLED:g}",
                     "presence": "of the tokens whose un-gated block output norm is at least "
                                 f"{PRESENCE_RADIUS:g} x the block's RMS active norm, the share "
                                 "with the block on",
                     "present_continuous": f"continuous and presence > {PRESENCE_MIN:g}",
                     "roles": {"featurizer": "a listed featurizer",
                               "untrained": "same shape and initialisation, not trained",
                               "random_sparse, coactive_sparse": "pseudo-blocks, gated codes",
                               "random_dense, coactive_dense": "pseudo-blocks, un-gated codes "
                                                               "(like for like)"},
                     "shares": "of the blocks active on at least min_count tokens",
                     "line_index, line_dim": "summarised over multi_dim blocks only"},
     "results": summary}, indent=2))
with open(out / "block_rank.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["featurizer", "role", "layer", "S", "stat", "n_used", "mean", "q05",
                                      "q25", "q50", "q75", "q95"])
    w.writeheader()
    w.writerows(table)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, len(layers), figsize=(5.4 * len(layers), 4.2), squeeze=False)
for ax, layer in zip(axes[0], layers):
    for name, v in hists.get(layer, {}).items():
        v = v[np.isfinite(v)]
        if len(v):                      # trained: solid; untrained: dotted; pseudo-blocks: dashed
            ls = ":" if name.startswith("untrained_") else "--" if "_sparse_S" in name or "_dense_S" in name else "-"
            ax.hist(v, bins=40, histtype="step", density=True, label=name, ls=ls)
    ax.axvline(a.multi_dim_threshold, ls="--", lw=1, color="gray")   # right of it: multi-dimensional
    ax.set_title(f"layer {layer}")
    ax.set_xlabel("participation ratio of the block's output")
    ax.set_ylabel("density")
    ax.legend(frameon=False, fontsize=6)
fig.tight_layout()
fig.savefig(out / "block_rank_hist.png", dpi=150)
print(f"wrote {a.out}/block_rank.json, block_rank.csv, block_rank_hist.png and per-layer npz files")
