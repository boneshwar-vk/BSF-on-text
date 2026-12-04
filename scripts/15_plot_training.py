#!/usr/bin/env python
"""Training curves of one or more runs, from their train_log.jsonl files. No GPU.

    python scripts/15_plot_training.py --run a_noauxk=artifacts/bsf/a_noauxk \
        --run a_auxk=artifacts/bsf/a_auxk --layers 23,30,35

Grid: one column per layer. Row 1 = train reconstruction loss (rolling mean) and
held-out nMSE (markers, logged every --eval-every steps of the trainer). Row 2 = dead
fraction of the training window. Writes the figure and a CSV with the same stem
(columns: run, layer, step, tokens, recon, heldout_nmse, dead_frac, aux, lr, elapsed_s).
"""
import argparse
from pathlib import Path

from bsf_text.bsf import resolve_path
from bsf_text.plots import plot_training

p = argparse.ArgumentParser()
p.add_argument("--run", action="append", required=True, metavar="NAME=DIR",
               help="label and run directory (artifacts/bsf/<run>); repeat")
p.add_argument("--layers", default="23,30,35")
p.add_argument("--out", default="results/figures/training_curves.png")
p.add_argument("--smooth", type=int, default=20, help="rolling mean over this many log points")
a = p.parse_args()

runs = {}
for spec in a.run:
    name, _, d = spec.partition("=")
    if not d:
        raise SystemExit(f"--run wants NAME=DIR, got {spec!r}")
    runs[name] = resolve_path(d)
    if not Path(runs[name]).is_dir():
        raise SystemExit(f"run directory not found: {d}")
layers = [int(x) for x in a.layers.split(",")]
out = resolve_path(a.out)
rows = plot_training(runs, layers, out, a.smooth)
print(f"{len(rows)} log records from {len(runs)} run(s) -> {a.out} and "
      f"{Path(a.out).with_suffix('.csv')}")
