#!/usr/bin/env python
"""Transfer probe with matched input counts (needs the featurizer weights and the cached
answer-token residuals of both corpora; Gemma only for --select cdla).

    python scripts/14_transfer_probe.py --id-data <halueval.jsonl> --ood-data <triviaqa.jsonl> \
        --featurizer raw:raw --featurizer gscope:gemmascope:variants=<sae_variants.json> \
        --featurizer topk:bsf:results/manifests/b_topk_s1.json \
        --featurizer bsf4:bsf:results/manifests/b_bsf_s4.json \
        --layers 23,30,35 --n-inputs 100,400 --seeds 0,1,2,3,4

Rules and definitions: bsf_text/probe_transfer.py. The jsonl files and their activation
caches are the pipeline's (scripts 01/02/07, or the original run's through the `reuse:`
config block).

Writes to --out (default results/probe):
    transfer_probe.json
    transfer_probe.csv          one row per fit (featurizer, kind, n_inputs, seed)
    transfer_probe_summary.csv  first-seed AUROC with its row-bootstrap interval; mean and sd
                                over seeds in separate columns (the sd reflects only the choice of C)
    transfer_probe_paired.csv   paired differences between rows of equal input count
"""
import argparse
import csv
import json

import numpy as np

from bsf_text.bsf import resolve_path
from bsf_text.config import acts_dir, data_path, load_config
from bsf_text.data.build import read_jsonl
from bsf_text.featurizers import load_featurizer, parse_specs, public_path, spec_layers
from bsf_text.probe_transfer import KINDS, cdla_unit_scores, load_residuals, run_transfer
from bsf_text.seeds import seed_everything

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--id-data", required=True)
p.add_argument("--ood-data", required=True)
p.add_argument("--featurizer", action="append", required=True, metavar="NAME:KIND[:ARG][,k=v]")
p.add_argument("--layers", default="23,30,35")
p.add_argument("--n-inputs", default=None, help="e.g. 100,400 (default: transfer_probe.n_inputs)")
p.add_argument("--kinds", default="norm,coords")
p.add_argument("--select", default=None, choices=["effect", "cdla"])
p.add_argument("--seeds", default=None, help="e.g. 0,1,2,3,4")
p.add_argument("--boot", type=int, default=None)
p.add_argument("--no-dense-reference", action="store_true", help="skip the raw_full row")
p.add_argument("--out", default="results/probe")
p.add_argument("--device", default=None)
a = p.parse_args()

cfg = load_config(a.config)
seed_everything(cfg.seed)
tp = cfg.transfer_probe
ints = lambda s: [int(x) for x in str(s).split(",") if x.strip()]
layers = ints(a.layers)
n_inputs = ints(a.n_inputs) if a.n_inputs else list(tp.n_inputs)
seeds = ints(a.seeds) if a.seeds else list(tp.seeds)
kinds = [k for k in a.kinds.split(",") if k]
if set(kinds) - set(KINDS):
    raise SystemExit(f"--kinds must be from {KINDS}")
select = a.select or tp.select
boot = int(a.boot or tp.boot)
dev = a.device or cfg.bsf.device
specs = parse_specs(a.featurizer)
for s in specs:
    missing = [l for l in layers if l not in spec_layers(s, int(cfg.activations.n_layers))]
    if missing:
        raise SystemExit(f"featurizer {s.name!r} has no layer(s) {missing}")
out = resolve_path(a.out)
out.mkdir(parents=True, exist_ok=True)

id_path, ood_path = data_path(cfg, a.id_data), data_path(cfg, a.ood_data)
id_rows, ood_rows = read_jsonl(id_path), read_jsonl(ood_path)
id_dir, ood_dir = acts_dir(cfg, id_path), acts_dir(cfg, ood_path)
pos = cfg.data.token_position
print(f"ID {len(id_rows)} rows, OOD {len(ood_rows)} rows; layers {layers}; position {pos}; "
      f"selection {select}; inputs {n_inputs}; seeds {seeds}")
X_id = load_residuals(id_rows, id_dir, layers, pos)
X_ood = load_residuals(ood_rows, ood_dir, layers, pos)
y = np.array([r["label"] for r in id_rows])
split = np.array([r["split"] for r in id_rows])
y_ood = np.array([r["label"] for r in ood_rows])

cdla = None
if select == "cdla":                       # the only path that needs Gemma: its unembedding
    from bsf_text.model import load_gemma
    g = load_gemma(cfg)
    W_U = g.W_U().to(dev)
    gain = g.final_norm_weight().to(dev) if cfg.cdla.variant == "ln_folded" else None
    del g
    train_hal = [r for r in id_rows if r["split"] == "train" and r["label"] == 1]
    cdla = lambda feat, layer: cdla_unit_scores(feat, train_hal, id_dir, layer, W_U,
                                                cfg.cdla.token_rule, gain)

loaders = {s.name: (lambda l, s=s: load_featurizer(s, l, dev, need_decoder=select == "cdla",
                                                    verify=cfg.bsf.verify_sha256, cfg=cfg))
           for s in specs}
res = run_transfer(cfg, loaders, layers, X_id, y, split, X_ood, y_ood, n_inputs, kinds, seeds,
                   select, boot, cdla, dense_reference=not a.no_dense_reference)

doc = {"config": {"layers": layers, "n_inputs": n_inputs, "kinds": kinds, "select": select,
                  "seeds": seeds, "boot": boot, "token_position": pos,
                  "id_data": public_path(id_path), "ood_data": public_path(ood_path),
                  "n_id": len(id_rows), "n_id_test": int((split == "test").sum()),
                  "n_ood": len(ood_rows)},
       "rows": res["rows"], "summary": res["summary"], "paired": res["paired"],
       "raw_full": res["raw_full"],
       "selected_columns": {"|".join(map(str, k)): v.tolist() for k, v in res["selected"].items()}}
(out / "transfer_probe.json").write_text(json.dumps(doc, indent=2))
for fname, rows, cols in (
        ("transfer_probe.csv", res["rows"],
         ["featurizer", "kind", "n_inputs", "n_inputs_actual", "seed", "C", "cv_auc", "id_auc",
          "ood_auc", "n_nonzero"]),
        ("transfer_probe_summary.csv", res["summary"],
         ["featurizer", "kind", "n_inputs", "n_inputs_actual", "first_seed", "id_auc", "id_ci_lo",
          "id_ci_hi", "ood_auc", "ood_ci_lo", "ood_ci_hi", "n_seeds", "id_seed_mean", "id_seed_sd",
          "ood_seed_mean", "ood_seed_sd"]),
        ("transfer_probe_paired.csv", res["paired"],
         ["a", "b", "n_inputs", "split", "diff", "ci_lo", "ci_hi", "p_boot"])):
    with open(out / fname, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
print(f"wrote {a.out}/transfer_probe.json and three csv files")
