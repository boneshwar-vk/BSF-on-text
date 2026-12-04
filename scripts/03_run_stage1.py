#!/usr/bin/env python
"""GATE 4 — Stage I: GPE and phase-zone localisation on BSF codes. DO NOT HARDCODE L23-35.

E is computed on every layer that has a trained BSF (results/bsf_variants.json).
Column i of E is layer `layers[i]`; the zone math runs in column indices and is
mapped back to layer ids. stage1.zone_mode decides which zone Stage II uses:
  localize  this run's dE (default; needs a contiguous trained set, e.g. --layers all)
  original  the zone of the original hallusae run (<hallusae_root>/results/stage1.json)
  paper     L23-35
  fixed     stage1.fixed_zone
"""
import argparse, json
import numpy as np, torch
from tqdm import tqdm

from bsf_text.config import load_config, log_decision, acts_dir, data_path
from bsf_text.seeds import seed_everything
from bsf_text.runtime import preflight
from bsf_text.bsf import BSFCodec, load_manifest, manifest_layers
from bsf_text.stage1_gpe import (MuAccumulator, gpe, localize_zone, growth_rates,
                                     phase_stats, sample_level_stats, bootstrap_zone,
                                     gpe_features, gpe_dim, is_contiguous, resolve_zone,
                                     PAPER_ZONE)
from bsf_text.data.build import read_jsonl

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--data", required=True)
p.add_argument("--bootstrap", type=int, default=0)
a = p.parse_args()

cfg = load_config(a.config)
seed_everything(cfg.seed)
preflight(cfg.runtime.min_free_gb, 0)

data = data_path(cfg, a.data)
rows = read_jsonl(data)
actdir = acts_dir(cfg, data)
manifest = load_manifest(cfg.bsf.manifest)
layers = manifest_layers(manifest)                 # column i of E  <->  layer layers[i]
space = cfg.gpe.space
zone_mode = cfg.stage1.zone_mode
dev = cfg.bsf.device
print(f"acts from {actdir}")
print(f"{len(layers)} trained layers: {layers}")
print(f"GPE space={space}  zone_mode={zone_mode}")
if zone_mode == "localize" and (not is_contiguous(layers) or layers[0] != 0):
    resolve_zone("localize", layers)               # raises with the explanation, before any work


def pooled(acts_layer):
    """acts_layer: [T, 3584] -> [3584]. The last generated answer token (data.token_position)."""
    return acts_layer.mean(0) if cfg.data.token_position == "mean" else acts_layer[-1]


def load(rid):
    z = np.load(actdir / f"{rid}.npz")
    return torch.from_numpy(z["acts"]).float()      # [42, T, 3584]


train_factual = [r for r in rows if r["split"] == "train" and r["label"] == 0]
print(f"mu_truth from {len(train_factual)} TRAIN-FACTUAL samples only (leakage guard)")

E = np.zeros((len(rows), len(layers)), dtype=np.float64)
labels = np.array([r["label"] for r in rows])

for i, l in enumerate(tqdm(layers, desc="layers")):
    codec = BSFCodec.load(manifest["layers"][l], dev, cfg.bsf.verify_sha256)
    feat = lambda v: gpe_features(codec.encode(v), space)
    mu_acc = MuAccumulator(gpe_dim(space, codec.n_blocks, codec.block_size), device=dev)
    for r in train_factual:                                  # pass 1: mu
        mu_acc.update(feat(pooled(load(r["id"])[l])))
    mu = mu_acc.mean()
    for j, r in enumerate(rows):                             # pass 2: energies
        E[j, i] = gpe(feat(pooled(load(r["id"])[l])), mu).item()
    codec.free()

# The zone decides which layers Stage II searches, which decides the probe's features.
# Deriving it from test samples is a leakage path, so localise on TRAIN ONLY and keep
# the all-sample curve alongside for comparison.
is_train = np.array([r["split"] == "train" for r in rows])
dE_all = E[labels == 1].mean(0) - E[labels == 0].mean(0)
dE = E[is_train & (labels == 1)].mean(0) - E[is_train & (labels == 0)].mean(0)
gamma = growth_rates(dE, cfg.localization.eps_rel)
gamma_signed = growth_rates(dE, mode="signed")

# Localisation (both Eq. 4 rules) is only meaningful on a contiguous layer grid.
contiguous = is_contiguous(layers)
loc_idx = zone_signed = None
if contiguous:
    try:
        s_, e_, gamma = localize_zone(dE, cfg.localization.k_consecutive,
                                      cfg.localization.theta_growth_pct,
                                      cfg.localization.eps_rel)
        loc_idx = (s_, e_)
    except RuntimeError as err:
        if zone_mode == "localize":
            raise
        print(f"  (localisation failed: {err})")
    # The paper's literal Eq. 4 divides by the SIGNED dE_{l-1}. Reported for comparison
    # only; the |dE|-floored zone above (stage1_gpe.growth_rates) is what downstream uses.
    try:
        zs = localize_zone(dE, cfg.localization.k_consecutive,
                           cfg.localization.theta_growth_pct, mode="signed")[:2]
        zone_signed = [layers[zs[0]], layers[zs[1]]]
    except RuntimeError:
        zone_signed = None
zone_localized = [layers[loc_idx[0]], layers[loc_idx[1]]] if loc_idx else None

orig_path = cfg.paths.hallusae_root / "results" / "stage1.json"
orig_zone = json.loads(orig_path.read_text())["zone"] if orig_path.exists() else None
zone, (i_start, i_end) = resolve_zone(zone_mode, layers, loc_idx, orig_zone,
                                      getattr(cfg.stage1, "fixed_zone", None))
l_start, l_end = zone

stats = phase_stats(dE, i_start, i_end)                      # unit = layers
# Train rows built mu_truth (train-factual) and localised the zone, so sample-level
# statistics over them are inflated. Use the held-out val+test rows only.
held = ~is_train
samp_stats = sample_level_stats(E[held], labels[held], i_start, i_end)   # unit = samples
print(f"\nZONE = L{l_start}-{l_end}  ({i_end - i_start + 1} trained layers, zone_mode={zone_mode})")
print(f"  localised on this run's dE (floored rule): "
      + (f"L{zone_localized[0]}-{zone_localized[1]}" if zone_localized
         else ("none" if contiguous else "n/a (non-contiguous trained layers)")))
print(f"  zone under literal signed Eq. 4: "
      + (f"L{zone_signed[0]}-{zone_signed[1]}" if zone_signed
         else ("none (no k-run of gamma>theta)" if contiguous else "n/a (non-contiguous)")))
print(f"  original hallusae (Gemma Scope) zone: "
      + (f"L{orig_zone[0]}-{orig_zone[1]}" if orig_zone else f"not found at {orig_path}"))
esc = stats["escalation_ratio"]
print(f"  dE[L{l_start}]={dE[i_start]:.4g}  dE[L{l_end}]={dE[i_end]:.4g}  "
      f"escalation={'n/a' if esc is None else f'{esc:.1f}x'}   (paper: L23-35, 20.7x)")
print("  -- effect size, unit = LAYERS --")
for k, v in stats.items():
    if isinstance(v, dict) and v.get("cohens_d") is not None:
        print(f"    {k}: d={v['cohens_d']:.2f} p={v['p']:.3g}")
print(f"  -- effect size, unit = SAMPLES, held-out val+test rows only (N={int(held.sum())}) --")
for k, v in samp_stats.items():
    print(f"    phase {k}: hal vs fact  d={v['cohens_d']:.2f} p={v['p']:.3g} df={v['df']}")

res = {"zone": [l_start, l_end], "n_layers": i_end - i_start + 1,
       "zone_mode": zone_mode, "layers": layers, "zone_indices": [i_start, i_end],
       "gpe_space": space, "bsf_run": manifest.get("run_name"),
       "zone_rule": "floored |dE_{l-1}| denominator (stage1_gpe.growth_rates)",
       "zones_by_rule": {"floored_abs": zone_localized, "signed_eq4": zone_signed},
       "zone_localized": zone_localized, "zone_original_hallusae": orig_zone,
       "delta_E": dE.tolist(), "gamma": np.nan_to_num(gamma, nan=0).tolist(),
       "gamma_signed_eq4": np.nan_to_num(gamma_signed, nan=0).tolist(),
       "stats": stats, "sample_level_stats": samp_stats,
       "sample_level_stats_rows": "val+test only (excludes the train rows that built "
                                  "mu_truth and localised the zone)",
       "sample_level_stats_n": int(held.sum()),
       "delta_E_all_samples": dE_all.tolist(),
       "localised_on": "train split only",
       "paper_zone": list(PAPER_ZONE), "paper_escalation": 20.7}
if a.bootstrap:
    if loc_idx is None:
        print("  bootstrap skipped: needs a localised zone on a contiguous layer grid")
    else:
        # Resample the SAME rows the reported zone was localised on (train), so the
        # bootstrap baseline is the localised zone. Compared in INDEX space.
        res["bootstrap"] = bootstrap_zone(E[is_train], labels[is_train], a.bootstrap, 0.8,
                                          cfg.localization.k_consecutive,
                                          cfg.localization.theta_growth_pct, cfg.seed,
                                          cfg.localization.eps_rel)
        res["bootstrap"]["resampled_rows"] = "train split only (same rows as the localised zone)"
        assert res["bootstrap"]["baseline_zone"] == list(loc_idx), res["bootstrap"]["baseline_zone"]
        res["bootstrap"]["baseline_zone_layers"] = zone_localized
        res["bootstrap"]["layer_ids"] = layers
        print(f"  bootstrap mean IoU = {res['bootstrap']['mean_iou']:.3f} (paper 0.925)")

np.save(cfg.paths.artifacts / f"gpe_per_sample_{space}.npy", E)
(cfg.paths.results / "stage1.json").write_text(json.dumps(res, indent=2))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(layers, dE, marker="o", ms=3, color="#c0392b")
ax.axvspan(l_start, l_end, color="#f1c40f", alpha=.25, label=f"zone L{l_start}-{l_end} ({zone_mode})")
ax.axhline(0, color="#888", lw=.8)
ax.set_xlabel("layer"); ax.set_ylabel(r"$\Delta E$  (hallucination $-$ factual)")
ax.set_title(f"Stage I (BSF, {space}): layer-wise GPE difference"); ax.legend(); fig.tight_layout()
fig.savefig(cfg.paths.results / "stage1_energy_curve.png", dpi=150)

log_decision("energy space", f"GPE uses the BSF code z (raw units), space={space} "
                     f"({'G' if space == 'block_norm' else 'G*S'}-d), not the reconstruction")
log_decision("token position", f"token_position={cfg.data.token_position}")
log_decision("GATE 4", f"zone L{l_start}-{l_end} via zone_mode={zone_mode}; localised="
                       f"{zone_localized}; original hallusae={orig_zone} (paper L23-35)")
if (l_start, l_end) != PAPER_ZONE:
    print(f"\n!! Zone differs from the paper. Proceed with YOUR zone; all downstream")
    print(f"   numbers shift. This is expected given the judgment calls in decisions.log.")
