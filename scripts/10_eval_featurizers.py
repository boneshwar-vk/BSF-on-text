#!/usr/bin/env python
"""Featurizer health and spliced-in loss on held-out generic text (needs Gemma, GPU).

    python scripts/10_eval_featurizers.py \
        --featurizer raw:raw --featurizer gscope:gemmascope:variants=<sae_variants.json> \
        --featurizer topk:bsf:results/manifests/b_topk_s1.json \
        --featurizer bsf4:bsf:results/manifests/b_bsf_s4.json --layers 23,30,35

Every featurizer sees the same tokens. Definitions are in bsf_text/eval_recon.py; the
held-out rows in bsf_text/evaltext.py: rows of the training stream after the rows each
listed BSF recorded as read (--skip-rows auto). For a run with no record the bound is
an estimate and a warning is printed; --skip-rows INT overrides.

Writes to --out (default results/eval):
    featurizer_eval.json    all numbers, with the dead-fraction curve per featurizer
    featurizer_eval.csv     one row per (layer, featurizer)
    splice_rows_L<l>.npz    per-row CE sums and counts (clean, zero, mean, each featurizer)
    nmse_vs_delta_ce.png, dead_vs_tokens.png
--max-loaded N (or eval.max_loaded) keeps at most N dictionaries on the GPU at a time.
The call still reads one set of held-out rows and writes one set of files, with the same
numbers as loading everything at once. Do not split a comparison over several calls with
--skip-rows auto instead: the skip depends on the runs listed, so they would read
different text.

Self-check, on the first batch at every layer and BEFORE the long passes: splicing the
residual back unchanged must leave the loss where it was (--raw-tol, default 1e-6). A
listed `raw` featurizer is checked again on all rows: nMSE 0, delta CE 0, both FLR 1.
"""
import argparse
import csv
import json
import math

import numpy as np
import torch

from bsf_text.bsf import load_manifest, resolve_path
from bsf_text.config import load_config
from bsf_text.eval_recon import CSV_COLS, csv_rows, plot_eval, run_eval
from bsf_text.evaltext import heldout_rows, resolve_skip_rows
from bsf_text.featurizers import load_featurizer, parse_specs, public_path, spec_layers
from bsf_text.seeds import seed_everything

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--featurizer", action="append", required=True, metavar="NAME:KIND[:ARG][,k=v]")
p.add_argument("--layers", default=None, help="e.g. 23,30,35 (default: eval.layers)")
p.add_argument("--health-tokens", type=float, default=None)
p.add_argument("--splice-tokens", type=float, default=None)
p.add_argument("--skip-rows", default=None, help="auto | INT (default: eval.text.skip_rows)")
p.add_argument("--batch-rows", type=int, default=None)
p.add_argument("--boot", type=int, default=1000)
p.add_argument("--raw-tol", type=float, default=1e-6,
               help="tolerance (nats per token) of the Raw self-check: splicing the residual "
                    "back unchanged must not move the loss. Two bf16 GPU forwards may not be "
                    "bit-identical, hence not 0")
p.add_argument("--max-loaded", type=int, default=None,
               help="at most this many featurizers on the GPU at a time (default: "
                    "eval.max_loaded; unset = all at once). Same rows, same numbers, same "
                    "files; one more pass of Gemma forwards per group")
p.add_argument("--out", default="results/eval")
p.add_argument("--device", default=None, help="featurizer device (default: bsf.device)")
a = p.parse_args()

cfg = load_config(a.config)
seed_everything(cfg.seed)
ev, t = cfg.eval, cfg.bsf.train
specs = parse_specs(a.featurizer)
layers = [int(x) for x in a.layers.split(",")] if a.layers else list(ev.layers)
for s in specs:
    missing = [l for l in layers if l not in spec_layers(s, cfg.activations.n_layers)]
    if missing:
        raise SystemExit(f"featurizer {s.name!r} has no layer(s) {missing}")
ctx = int(ev.text.ctx or t.ctx)
n_health = int(a.health_tokens or ev.health_tokens)
n_splice = int(a.splice_tokens or ev.splice_tokens)
batch_rows = int(a.batch_rows or ev.text.seqs_per_forward)
manifests = [load_manifest(s.arg) for s in specs if s.kind == "bsf"]
skip = resolve_skip_rows(a.skip_rows, manifests, cfg, ctx)     # skip_rows, and whether estimated
skip_rows = skip["skip_rows"]
dev = a.device or cfg.bsf.device
out = resolve_path(a.out)
out.mkdir(parents=True, exist_ok=True)
print(f"featurizers: {[s.name for s in specs]}  layers {layers}")
print(f"held-out text: skip {skip_rows:,} rows of {ctx} tokens, then {n_health:,} health tokens "
      f"(first {n_splice:,} also spliced)")

from bsf_text.model import load_gemma
from bsf_text.runtime import preflight

preflight(cfg.runtime.min_free_gb, 0)
g = load_gemma(cfg)
g.model.requires_grad_(False)
rows = heldout_rows(g.tok, t, n_health, skip_rows, ctx)
n_splice_rows = min(len(rows), max(1, math.ceil(n_splice / (ctx - 1))))


max_loaded = a.max_loaded if a.max_loaded is not None else getattr(ev, "max_loaded", None)
loaders = [lambda layer, s=s: load_featurizer(s, layer, dev, need_decoder=True,
                                              verify=cfg.bsf.verify_sha256, cfg=cfg) for s in specs]
if max_loaded:
    print(f"at most {max_loaded} featurizer(s) loaded at a time: "
          f"{-(-len(specs) // max(1, int(max_loaded)))} pass(es) over the text per layer")
res, per_row = run_eval(g, rows, n_splice_rows, layers, loaders, batch_rows, boot=a.boot,
                        seed=cfg.seed, raw_tol=a.raw_tol, max_loaded=max_loaded)
res["config"] = {"featurizers": {s.name: {"kind": s.kind, "opts": {k: public_path(v) if k in (
                     "variants", "dir") else v for k, v in s.opts.items()},
                     "arg": public_path(s.arg) if s.arg else None} for s in specs},
                 "max_loaded": max_loaded,
                 "layers": layers, "model": cfg.model.name, "dataset": t.dataset,
                 "dataset_config": getattr(t, "dataset_config", None), "seed": cfg.seed}
res["tokens"] = {"health": n_health, "splice": n_splice, **skip, "ctx": ctx,
                 "rows": len(rows), "splice_rows": n_splice_rows}
(out / "featurizer_eval.json").write_text(json.dumps(res, indent=2))
with open(out / "featurizer_eval.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(CSV_COLS))
    w.writeheader()
    w.writerows(csv_rows(res))
for layer, d in per_row.items():
    np.savez(out / f"splice_rows_L{layer}.npz", **d)
plot_eval(res, out)
print(f"wrote {a.out}/featurizer_eval.json, .csv, splice_rows_L*.npz and two figures")
