#!/usr/bin/env python
"""Which cached position and which labels reproduce the earlier analysis?
(Needs the Gemma Scope weights and the cached residuals of the KLE run; no Gemma.)

    python scripts/18_repro_check.py --gs $GS --kle-out $KLE_OUT --kle-run $KLE_RUN

The earlier analysis used Gemma Scope at the 13 layers 23 to 35. It reported four
numbers: the AUROC of the energy, of KLE and of both, and Spearman(KLE, energy). Which
cached position (resid_last.npy, resid_mean.npy, ...) and which labels (re-judged, or
the run's SQuAD-F1) they belong to is not recorded. This script does not guess: it runs
the downstream computation of script 13 (bsf_text/downstream.py) for every
resid_<variant>.npy in KLE_OUT and for both label sets, prints the four numbers of each
combination next to the targets, and names the combination that matches within --tol.

Then set KLE_VARIANT to the matching position for the plan's downstream commands
(scripts/run_plan.py reads it; default last). If the SQuAD-F1 labels matched, the
earlier analysis did not use the re-judged labels: say so with the results, and drop
--labels from the downstream commands only if you want to continue that analysis as it was.

The targets are from the authors' earlier, unpublished analysis. They are targets for a
reproduction, not results of this repository. --target-* and --tol change them.

Writes <out>/repro_check.json (file names only, no absolute paths) and caches the
energies in <out>/energy_repro_<variant>_<labels>.npz. Exit code 1 if nothing matches.
KLE_RUN holds a pickle: your own files only.
"""
import argparse
import json
import os
import sys
from pathlib import Path

from bsf_text.bsf import resolve_path
from bsf_text.bsf_train import resolve_layers
from bsf_text.config import load_config
from bsf_text.downstream import (TARGET_NOTE, TARGETS, compare_to_targets, featurizer_energies,
                                 load_inputs, resid_variants, set_metrics)
from bsf_text.featurizers import parse_spec, public_path

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--gs", default=None, help="Gemma Scope variants JSON (env GS)")
p.add_argument("--featurizer", default=None,
               help="instead of --gs: a full spec, e.g. gscope:gemmascope:dir=<local dir>,l0=30")
p.add_argument("--kle-out", default=None, help="env KLE_OUT, else external.kle_out")
p.add_argument("--kle-run", default=None, help="env KLE_RUN, else external.kle_run")
p.add_argument("--layers", default="23-35", help="the earlier analysis' band")
p.add_argument("--variants", default=None, help="comma-separated; default: every resid_<variant>.npy")
p.add_argument("--kle-measure", default=None)
p.add_argument("--centroid", default="loo", choices=["loo", "full"])
p.add_argument("--cv-repeats", type=int, default=None)
p.add_argument("--seed", type=int, default=None)
p.add_argument("--tol", type=float, default=0.002)
p.add_argument("--target-energy", type=float, default=TARGETS["auroc_energy"])
p.add_argument("--target-kle", type=float, default=TARGETS["auroc_kle"])
p.add_argument("--target-both", type=float, default=TARGETS["auroc_both"])
p.add_argument("--target-spearman", type=float, default=TARGETS["spearman_kle"])
p.add_argument("--recompute", action="store_true")
p.add_argument("--batch", type=int, default=128)
p.add_argument("--out", default="results/downstream")
p.add_argument("--device", default=None)
a = p.parse_args()

cfg = load_config(a.config)
ds, ext = cfg.downstream, cfg.external
kle_out = a.kle_out or os.environ.get("KLE_OUT") or ext.kle_out
kle_run = a.kle_run or os.environ.get("KLE_RUN") or ext.kle_run
gs = a.gs or os.environ.get("GS")
if not kle_out or not kle_run or not (gs or a.featurizer):
    raise SystemExit("give --gs (or --featurizer), --kle-out and --kle-run, or set GS, KLE_OUT, KLE_RUN")
spec = parse_spec(a.featurizer or f"gscope:gemmascope:variants={gs}")
measure = a.kle_measure or ds.kle_measure
cv_repeats = int(a.cv_repeats or ds.cv_repeats)
seed = cfg.seed if a.seed is None else a.seed
thr = float(ds.acc_threshold)
dev = a.device or cfg.bsf.device
layers = resolve_layers(a.layers, int(cfg.activations.n_layers))
targets = {"auroc_energy": a.target_energy, "auroc_kle": a.target_kle,
           "auroc_both": a.target_both, "spearman_kle": a.target_spearman}
out = resolve_path(a.out)
out.mkdir(parents=True, exist_ok=True)

have = resid_variants(kle_out)
variants = [v.strip() for v in a.variants.split(",") if v.strip()] if a.variants else have
if not variants:
    raise SystemExit(f"no resid_<variant>.npy in {Path(kle_out).name}")
missing = [v for v in variants if v not in have]
if missing:
    raise SystemExit(f"--variants {','.join(missing)}: no resid_<variant>.npy of that name in "
                     f"{Path(kle_out).name}; present: {have}")
rejudged = Path(kle_out) / "labels_rejudged.json"
label_sets = ([("rejudged", rejudged)] if rejudged.is_file() else []) + [("squad_f1", None)]
print(f"{spec.name} at layers {layers[0]}-{layers[-1]} ({len(layers)} layers), measure {measure!r}, "
      f"centroid {a.centroid}; positions {variants}; labels {[n for n, _ in label_sets]}")

rows = []
for variant in variants:
    for lname, lpath in label_sets:
        quiet = lambda *x, **k: None
        inp = load_inputs(kle_out, kle_run, variant, lpath, measure, thr, log=quiet)
        E, _ = featurizer_energies(spec, inp, layers, cfg, dev,
                                   out / f"energy_repro_{variant}_{lname}.npz", a.recompute, a.batch)
        r = set_metrics(E, list(range(len(layers))), inp, a.centroid, None, 1, cv_repeats, seed, thr)
        cmp = compare_to_targets(r["point"], targets, a.tol)
        rows.append({"variant": variant, "labels": lname, "n_questions": r["n_questions"],
                     "n_wrong": r["n_wrong"], **cmp})

M = (("auroc_energy", "AUROC energy"), ("auroc_kle", "AUROC KLE"), ("auroc_both", "AUROC both"),
     ("spearman_kle", "Spearman"))
cell = lambda c: f"{c['value']:8.4f} {'ok' if c['ok'] else format(c['diff'], '+.4f'):>7s}"
print(f"\n{'position':10s} {'labels':10s} " + " ".join(f"{t:>16s}" for _, t in M) + "   (value, difference to the target)")
print(f"{'target':10s} {'':10s} " + " ".join(f"{targets[m]:8.4f}{'':8s}" for m, _ in M) + f"   tolerance {a.tol:g}")
for r in rows:
    print(f"{r['variant']:10s} {r['labels']:10s} " + " ".join(cell(r[m]) for m, _ in M)
          + ("   MATCH" if r["match"] else ""))
hits = [r for r in rows if r["match"]]
doc = {"featurizer": {"name": spec.name, "kind": spec.kind,
                      "opts": {k: public_path(v) if k in ("variants", "dir") else v
                               for k, v in spec.opts.items()}},
       "layers": layers, "kle_measure": measure, "centroid": a.centroid, "cv_repeats": cv_repeats,
       "seed": seed, "acc_threshold": thr, "tol": a.tol, "targets": targets,
       "targets_note": TARGET_NOTE, "combinations": rows,
       "matches": [{"variant": r["variant"], "labels": r["labels"]} for r in hits]}
(out / "repro_check.json").write_text(json.dumps(doc, indent=2))
print(f"\nwrote {a.out}/repro_check.json")
if not hits:
    best = min(rows, key=lambda r: max(abs(r[m]["diff"]) for m, _ in M))
    print(f"NO combination reproduces the targets within {a.tol:g}. Closest: position "
          f"{best['variant']!r}, labels {best['labels']!r} (largest difference "
          f"{max(abs(best[m]['diff']) for m, _ in M):.4f}). Do not read new downstream numbers "
          "before this is understood: check the corpus (scripts/17_check_inputs.py --only repro), "
          "the Gemma Scope variants file and the KLE measure.")
    sys.exit(1)
for r in hits:
    print(f"MATCH: position {r['variant']!r} with the {r['labels']} labels reproduces the earlier "
          f"analysis. Set KLE_VARIANT={r['variant']}"
          + ("." if r["labels"] == "rejudged" else
             ". The earlier analysis used the run's SQuAD-F1 labels, not the re-judged ones: "
             "the plan's downstream commands pass --labels (re-judged); drop it only to continue "
             "the earlier analysis as it was, and say which labels a number uses."))
if len(hits) > 1:
    print("More than one combination matches within the tolerance; lower --tol to separate them.")
