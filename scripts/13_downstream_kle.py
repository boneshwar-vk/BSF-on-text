#!/usr/bin/env python
"""Downstream comparison on the KLE corpus: does the energy of each featurizer predict a
wrong answer, and does it add to KLE? (Needs the featurizer weights and the cached
residuals of the KLE run; no Gemma.)

    python scripts/13_downstream_kle.py --kle-out <dir> --kle-run <dir> \
        --labels <dir>/labels_rejudged.json --variant last --layers 23,30,35 --also-per-layer \
        --featurizer raw:raw --featurizer gscope:gemmascope:variants=<sae_variants.json> \
        --featurizer topk:bsf:results/manifests/b_topk_s1.json \
        --featurizer bsf4:bsf:results/manifests/b_bsf_s4.json

Inputs (the ORIGINAL run's artifacts, read-only):
    <kle-out>/records.json, <kle-out>/resid_<variant>.npy  ([N, 42, 3584] float16)
    <kle-run>/uncertainty_measures.pkl (or files/ below it). A pickle: your own files only.

Definitions: bsf_text/energy.py (energy, leave-one-question-out centroid) and
bsf_text/stats.py (metrics, shared question bootstrap, paired differences). The row
score is the plain mean of the energies over the layer set, as in the earlier analysis.
The computation itself is in bsf_text/downstream.py. scripts/18_repro_check.py runs it
for Gemma Scope at layers 23-35 over every cached position and both label sets, and
says which combination reproduces the earlier analysis: use that --variant here.

Writes to --out (default results/downstream), with _<tag> if --tag is given:
    downstream.json, downstream.csv (featurizer,layer_set,metric,value,ci_lo,ci_hi),
    paired.csv (a,b,layer_set,metric,diff,ci_lo,ci_hi,p_boot,p_holm), downstream.png,
    (p_holm is adjusted over ALL rows of paired.csv and cannot be below rows * 2 / (boot + 1);
    the JSON holds that floor as paired_p_floor, and a warning is printed if it is above 0.05)
    energy_<name>_<variant>.npz (cache; --recompute ignores it)
"""
import argparse
import csv
import json

from bsf_text.bsf import resolve_path
from bsf_text.bsf_train import resolve_layers
from bsf_text.config import load_config
from bsf_text.downstream import featurizer_energies, load_inputs, set_metrics
from bsf_text.featurizers import parse_specs, public_path
from bsf_text.stats import METRICS, ci95, holm, holm_floor, paired_diff, summarise

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--kle-out", default=None, help="dir with records.json and resid_<variant>.npy")
p.add_argument("--kle-run", default=None, help="dir with uncertainty_measures.pkl")
p.add_argument("--variant", default=None, help="which cached position: last | mean | pre")
p.add_argument("--labels", default=None, help="re-judged labels JSON (default: the run's SQuAD-F1)")
p.add_argument("--featurizer", action="append", required=True, metavar="NAME:KIND[:ARG][,k=v]")
p.add_argument("--layers", default="23,30,35", help="e.g. 23,30,35 or 23-35")
p.add_argument("--also-per-layer", action="store_true")
p.add_argument("--centroid", default="loo", choices=["loo", "full"])
p.add_argument("--kle-measure", default=None)
p.add_argument("--boot", type=int, default=None)
p.add_argument("--cv-repeats", type=int, default=None)
p.add_argument("--seed", type=int, default=None)
p.add_argument("--tag", default=None)
p.add_argument("--recompute", action="store_true")
p.add_argument("--batch", type=int, default=128)
p.add_argument("--out", default="results/downstream")
p.add_argument("--device", default=None)
a = p.parse_args()

cfg = load_config(a.config)
ds, ext = cfg.downstream, cfg.external
kle_out, kle_run = a.kle_out or ext.kle_out, a.kle_run or ext.kle_run
if not kle_out or not kle_run:
    raise SystemExit("give --kle-out and --kle-run (or external.kle_out / external.kle_run)")
variant = a.variant or ds.variant
measure = a.kle_measure or ds.kle_measure
boot = int(a.boot or ds.boot)
cv_repeats = int(a.cv_repeats or ds.cv_repeats)
seed = cfg.seed if a.seed is None else a.seed
thr = float(ds.acc_threshold)
dev = a.device or cfg.bsf.device
specs = parse_specs(a.featurizer)
layers = resolve_layers(a.layers, int(cfg.activations.n_layers))
out = resolve_path(a.out)
out.mkdir(parents=True, exist_ok=True)
sfx = f"_{a.tag}" if a.tag else ""

# ---------------------------------------------------------------- inputs
inp = load_inputs(kle_out, kle_run, variant, a.labels, measure, thr)
recs, kle = inp["recs"], inp["kle"]

# ---------------------------------------------------------------- energies
E = {}
meta = {}
for s in specs:
    E[s.name], meta[s.name] = featurizer_energies(
        s, inp, layers, cfg, dev, out / f"energy_{s.name}_{variant}.npz", a.recompute, a.batch)

# ---------------------------------------------------------------- metrics
name_of = lambda ls: "L" + "+".join(str(l) for l in ls) if len(ls) <= 4 else f"L{ls[0]}-{ls[-1]}x{len(ls)}"
sets = {name_of(layers): list(range(len(layers)))}
if a.also_per_layer and len(layers) > 1:
    sets.update({f"L{l}": [j] for j, l in enumerate(layers)})
res, idx = {}, None
for s in specs:
    res[s.name] = {}
    for set_name, cols in sets.items():
        r = set_metrics(E[s.name], cols, inp, a.centroid, idx, boot, cv_repeats, seed, thr)
        idx = r["idx"]                                            # shared by everything below
        res[s.name][set_name] = r
        pt = r["point"]
        print(f"  {s.name:12s} {set_name:14s} AUROC energy {pt['auroc_energy']:.4f}  "
              f"KLE {pt['auroc_kle']:.4f}  both {pt['auroc_both']:.4f} (gain {pt['gain']:+.4f})  "
              f"rho {pt['spearman_kle']:+.3f}  partial {pt['spearman_kle_partial']:+.3f}")
first = res[specs[0].name][next(iter(sets))]
doc = {"config": {"variant": variant, "centroid": a.centroid, "kle_measure": measure,
                  "labels": public_path(a.labels) if a.labels else "squad_f1", "boot": boot,
                  "cv_repeats": cv_repeats, "seed": seed, "acc_threshold": thr, "layers": layers,
                  "row_score": "plain mean of the energies over the layer set"},
       "n_questions": first["n_questions"], "n_wrong": first["n_wrong"],
       "layer_sets": {k: [layers[j] for j in v] for k, v in sets.items()},
       "kle": {"auroc": first["point"]["auroc_kle"], "ci": ci95(first["samples"]["auroc_kle"])},
       "featurizers": {s.name: {**meta[s.name],
                                "sets": {k: {m: v for m, v in summarise(r).items() if m in METRICS}
                                         for k, r in res[s.name].items()}} for s in specs},
       "paired": []}
rows_csv = [{"featurizer": n, "layer_set": k, "metric": m, "value": v["value"],
             "ci_lo": v["ci"][0], "ci_hi": v["ci"][1]}
            for n, f in doc["featurizers"].items() for k, st in f["sets"].items() for m, v in st.items()]
names = [s.name for s in specs]
for i, na in enumerate(names):
    for nb in names[i + 1:]:
        for k in sets:
            ra, rb = res[na][k], res[nb][k]
            for m in METRICS:
                d = paired_diff(ra["samples"][m], rb["samples"][m], ra["point"][m], rb["point"][m])
                doc["paired"].append({"a": na, "b": nb, "layer_set": k, "metric": m, "diff": d["diff"],
                                      "ci_lo": d["ci"][0], "ci_hi": d["ci"][1], "p_boot": d["p"]})
# Many comparisons: featurizer pairs x layer sets x metrics. p_holm adjusts over ALL of them.
for row, ph in zip(doc["paired"], holm([r["p_boot"] for r in doc["paired"]])):
    row["p_holm"] = float(ph)
# p_boot >= 2 / (boot + 1), so p_holm >= rows * 2 / (boot + 1): with many rows and few
# resamples no row can pass, whatever the data. Say so instead of printing a dead column.
doc["paired_p_floor"] = {"n_rows": len(doc["paired"]), "boot": boot, "p_boot": 2.0 / (boot + 1),
                         "p_holm": holm_floor(len(doc["paired"]), boot)}
if doc["paired"] and doc["paired_p_floor"]["p_holm"] > 0.05:
    print(f"WARNING: p_holm cannot be below {doc['paired_p_floor']['p_holm']:.3f} here "
          f"({len(doc['paired'])} paired rows, {boot} resamples), so no difference can be "
          f"significant at 0.05 after the Holm adjustment. Use --boot >= "
          f"{40 * len(doc['paired'])} or fewer comparisons (featurizers, --also-per-layer).")
(out / f"downstream{sfx}.json").write_text(json.dumps(doc, indent=2))
for fname, rows, cols in ((f"downstream{sfx}.csv", rows_csv,
                           ["featurizer", "layer_set", "metric", "value", "ci_lo", "ci_hi"]),
                          (f"paired{sfx}.csv", doc["paired"],
                           ["a", "b", "layer_set", "metric", "diff", "ci_lo", "ci_hi", "p_boot",
                            "p_holm"])):
    with open(out / fname, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

main = next(iter(sets))
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
for ax, metric, title in ((axes[0], "auroc_energy", "AUROC of the energy (wrong answer)"),
                          (axes[1], "gain", "AUROC gain over KLE alone")):
    vals = [doc["featurizers"][n]["sets"][main][metric] for n in names]
    y = [v["value"] for v in vals]
    err = [[v["value"] - v["ci"][0] for v in vals], [v["ci"][1] - v["value"] for v in vals]]
    ax.errorbar(range(len(names)), y, yerr=err, fmt="o", capsize=3)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_title(f"{title}\n{main}, 95% question bootstrap", fontsize=9)
    if metric == "auroc_energy":
        ax.axhline(doc["kle"]["auroc"], ls="--", lw=1, color="gray", label="KLE alone")
        ax.legend(frameon=False, fontsize=8)
    else:
        ax.axhline(0.0, ls="--", lw=1, color="gray")
fig.tight_layout()
fig.savefig(out / f"downstream{sfx}.png", dpi=150)
print(f"wrote {a.out}/downstream{sfx}.json, .csv, paired{sfx}.csv, downstream{sfx}.png")
