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
--layers 23-35 with a Gemma Scope featurizer reproduces that analysis.

Writes to --out (default results/downstream), with _<tag> if --tag is given:
    downstream.json, downstream.csv (featurizer,layer_set,metric,value,ci_lo,ci_hi),
    paired.csv (a,b,layer_set,metric,diff,ci_lo,ci_hi,p_boot,p_holm), downstream.png,
    (p_holm is adjusted over ALL rows of paired.csv and cannot be below rows * 2 / (boot + 1);
    the JSON holds that floor as paired_p_floor, and a warning is printed if it is above 0.05)
    energy_<name>_<variant>.npz (cache; --recompute ignores it)
"""
import argparse
import csv
import hashlib
import json

import numpy as np

from bsf_text import kle_io
from bsf_text.bsf import resolve_path
from bsf_text.bsf_train import resolve_layers
from bsf_text.config import load_config
from bsf_text.energy import compute_energies
from bsf_text.featurizers import (featurizer_identity, load_featurizer, parse_specs, public_path,
                                  spec_layers)
from bsf_text.stats import (METRICS, ci95, downstream_metrics, holm, holm_floor, paired_diff,
                            summarise)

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
from pathlib import Path

recs = kle_io.load_records(kle_out, a.labels)
X = np.load(Path(kle_out) / f"resid_{variant}.npy", mmap_mode="r")
N = X.shape[0]
assert N == len(recs), f"{N} cached rows but {len(recs)} records"
acc = np.array([r["accuracy"] for r in recs], float)
is_ml = np.array([r["is_most_likely"] for r in recs], bool)
groups = np.array(kle_io.question_groups(recs))
correct = ~is_ml & (acc > thr)                       # centroid rows: sampled and right
print(f"{N} generations, {int(correct.sum())} in the centroid, {len(set(groups.tolist()))} questions")
files = kle_io.find_run_files(kle_run)
if "uncertainty" not in files:
    raise SystemExit(f"uncertainty_measures.pkl not found under {Path(kle_run).name} or its files/")
tab = kle_io.measure_table(kle_io.load_uncertainty(files["uncertainty"]))
if measure not in tab:
    raise SystemExit(f"measure {measure!r} not in uncertainty_measures.pkl; have e.g. {sorted(tab)[:8]}")
kle = np.asarray(tab[measure], float)
sig = hashlib.sha256(correct.tobytes() + groups.astype(np.int64).tobytes()).hexdigest()[:16]

# ---------------------------------------------------------------- energies
E = {}
meta = {}
for s in specs:
    have = spec_layers(s, int(cfg.activations.n_layers))
    missing = [l for l in layers if l not in have]
    if missing:
        raise SystemExit(f"featurizer {s.name!r} has no layer(s) {missing}")
    cache = out / f"energy_{s.name}_{variant}.npz"
    # what the cached energies belong to: rows, labels, feature space, and the CONTENT of
    # the weights (file hashes, not file names: two files with one name must not collide)
    ident = hashlib.sha256(json.dumps([sig, s.opts.get("space"),
                                       featurizer_identity(s, layers, cfg)]).encode()).hexdigest()[:16]
    load = lambda l, s=s: load_featurizer(s, l, dev, need_decoder=False,
                                          verify=cfg.bsf.verify_sha256, cfg=cfg)
    z = np.load(cache, allow_pickle=False) if cache.exists() and not a.recompute else None
    if z is not None and str(z["ident"]) == ident and z["layers"].tolist() == layers:
        cols = list(range(len(layers)))
        E[s.name] = {"loo": z["E_loo"][:, cols], "full": z["E_full"][:, cols]}
        meta[s.name] = {"space": str(z["space"]), "describe": str(z["describe"]), "kind": s.kind}
        print(f"{s.name}: energies from cache")
        continue
    print(f"{s.name}: computing energies at layers {layers}")
    f0 = load(layers[0])
    desc = f0.describe
    f0.free()
    E_loo, E_full, space, _ = compute_energies(load, X, layers, correct, groups,
                                               s.opts.get("space"), a.batch)
    np.savez(cache, E_loo=E_loo, E_full=E_full, layers=np.array(layers), space=space, ident=ident,
             describe=desc)
    E[s.name] = {"loo": E_loo, "full": E_full}
    meta[s.name] = {"space": space, "describe": desc, "kind": s.kind}

# ---------------------------------------------------------------- metrics
name_of = lambda ls: "L" + "+".join(str(l) for l in ls) if len(ls) <= 4 else f"L{ls[0]}-{ls[-1]}x{len(ls)}"
sets = {name_of(layers): list(range(len(layers)))}
if a.also_per_layer and len(layers) > 1:
    sets.update({f"L{l}": [j] for j, l in enumerate(layers)})
res, idx = {}, None
for s in specs:
    res[s.name] = {}
    for set_name, cols in sets.items():
        g_row = E[s.name][a.centroid][:, cols].mean(1)            # plain mean over the layer set
        r = downstream_metrics(g_row, recs, kle, idx, boot, cv_repeats, seed, thr)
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
