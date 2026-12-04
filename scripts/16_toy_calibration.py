#!/usr/bin/env python
"""What the block statistics of script 11 read when the answer is known (CPU, minutes;
no Gemma, no GPU, no downloads).

    python scripts/16_toy_calibration.py                       # all worlds, both regimes
    python scripts/16_toy_calibration.py --worlds lines,circles --regimes uncrowded --sizes 2

Synthetic residual streams with planted structure (bsf_text/toy_calibration.py): only
one-dimensional features (`lines`), plus planted 2-D circles (`circles`), plus planted
2-spheres in 3-D (`spheres`); a regime with little superposition and a crowded one. An
S=1 featurizer and one BSF per block size are trained with the repo's own trainer, and
script 11's analysis runs with every control (untrained BSF; random and co-active
pseudo-blocks, sparse and dense). The ground truth is known: which blocks hold a planted
plane. A share statistic is right when it equals the share of such blocks.

Writes to --out (default results/toy_calibration):
    toy_calibration.json   config, definitions, one row per (regime, world, featurizer or
                           control), and the verdict per (regime, block size, statistic)
    toy_calibration.csv    the rows
    toy_calibration.png    statistic against truth, per regime, world and block size
"""
import argparse
import csv
import json
import time

from bsf_text.block_rank import (LINE_CONTINUOUS, MULTI_DIM_THRESHOLD, PRESENCE_MIN,
                                 PRESENCE_RADIUS)
from bsf_text.bsf import resolve_path
from bsf_text.toy_calibration import (CAPTURE_MIN, CSV_COLS, REGIMES, WORLDS, calibrate, plot)

p = argparse.ArgumentParser()
p.add_argument("--worlds", default=",".join(WORLDS), help=f"from {WORLDS}")
p.add_argument("--regimes", default=",".join(REGIMES), help=f"from {tuple(REGIMES)}")
p.add_argument("--sizes", default="2,4", help="block sizes of the trained BSFs")
p.add_argument("--steps", type=int, default=4000, help="training steps per featurizer (batch 256)")
p.add_argument("--train-tokens", type=int, default=60000)
p.add_argument("--test-tokens", type=int, default=20000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="results/toy_calibration")
a = p.parse_args()

worlds = [w for w in a.worlds.split(",") if w]
regimes = [r for r in a.regimes.split(",") if r]
if set(worlds) - set(WORLDS) or set(regimes) - set(REGIMES):
    raise SystemExit(f"--worlds from {WORLDS}, --regimes from {tuple(REGIMES)}")
sizes = tuple(int(x) for x in a.sizes.split(",") if x)
out = resolve_path(a.out)
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
res = calibrate(worlds, regimes, sizes=sizes, steps=a.steps, n_train=a.train_tokens,
                n_test=a.test_tokens, seed=a.seed)
v = res["verdict"]
print("\nverdict (a statistic is right if it equals the true share of blocks that hold a planted "
      f"feature, within {v['tol']:g}, for the trained BSF and its like-for-like controls):")
for k, c in v["cells"].items():
    print(f"  {k:44s} lines {c['trained_lines']:.2f}  circles {c['trained_circles']:.2f}  truth "
          f"{c['truth_circles']:.2f}  largest error {c['max_abs_error']:.2f} ({c['worst_row']})  "
          + ("PASSES" if c["passes"] else "fails" if c["informative"]
             else "not informative: the trained BSF holds no planted circle"))
print(f"passing: {v['passing'] or 'none'}")
doc = {"config": {"worlds": worlds, "regimes": {r: REGIMES[r] for r in regimes}, "sizes": list(sizes),
                  "steps": a.steps, "train_tokens": a.train_tokens, "test_tokens": a.test_tokens,
                  "seed": a.seed, "seconds": round(time.time() - t0, 1)},
       "definitions": {
           "true_frac_planted": f"share of blocks whose atoms span one planted plane (capture > {CAPTURE_MIN:g})",
           "frac_continuous": f"pr_out > {MULTI_DIM_THRESHOLD:g} and line_index < {LINE_CONTINUOUS:g}",
           "frac_present_continuous": f"continuous and presence > {PRESENCE_MIN:g}",
           "presence": "of the tokens whose un-gated block output norm is at least "
                       f"{PRESENCE_RADIUS:g} x the block's RMS active norm, the share with the block on",
           "precision, recall": "of frac_present_continuous for the blocks that hold a planted plane",
           "frac_planes_recovered": "share of planted planes held by some block (S=1: by the best "
                                    "dim(plane) single units)",
           "passes": "informative (the trained BSF holds planted circles) and the largest "
                     "|statistic - true_frac_planted| over trained, untrained, random_dense and "
                     "coactive_dense in the worlds lines and circles is within tol"},
       "rows": res["rows"], "verdict": v}
(out / "toy_calibration.json").write_text(json.dumps(doc, indent=2))
with open(out / "toy_calibration.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(CSV_COLS))
    w.writeheader()
    w.writerows(res["rows"])
plot(res["rows"], out / "toy_calibration.png")
print(f"wrote {a.out}/toy_calibration.json, .csv, .png in {time.time() - t0:.0f}s")
