#!/usr/bin/env python
"""GATE 5 — Stage II: C-DLA attribution per BSF block + concentration diagnostics.

    P   = einsum('gsd,d->gs', W_dec_blocks, dv)     C_g = (z_raw_g * P_g).sum(-1)

sum_g C_g = (x_hat - mu) . dv exactly (tests/test_bsf_math.py). Candidates are the
(layer, block) pairs of the zone layers that have a trained BSF.

The hallusae Gini < 0.7 FAIL gate is gone: the paper's .912 / .414 refer to 131k
scalar features x 13 layers and are not comparable to n_layers x G blocks. Instead
the same accumulation is re-run with dv of a RANDOM token pair (cdla.null_control), and
Gini(observed) - Gini(null) is reported. Informational only; never fails the run.
"""
import argparse, json
import numpy as np, torch
from scipy.stats import spearmanr
from tqdm import tqdm

from bsf_text.config import load_config, log_decision, acts_dir, data_path
from bsf_text.seeds import seed_everything
from bsf_text.runtime import preflight
from bsf_text.bsf import BSFCodec, load_manifest, manifest_layers
from bsf_text.stage2_cdla import (CDLAAccumulator, cdla_block_scores, block_readout,
                                      contrast_vector, null_contrast_vector, pick_tokens,
                                      concentration)
from bsf_text.model import load_gemma
from bsf_text.data.build import read_jsonl

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--data", required=True)
a = p.parse_args()

cfg = load_config(a.config)
seed_everything(cfg.seed)
preflight(cfg.runtime.min_free_gb, 0)
dev = cfg.bsf.device

zone = json.loads((cfg.paths.results / "stage1.json").read_text())["zone"]
manifest = load_manifest(cfg.bsf.manifest)
trained = manifest_layers(manifest)
zone_range = list(range(zone[0], zone[1] + 1))
layers = [l for l in zone_range if l in trained]
missing = [l for l in zone_range if l not in trained]
print(f"zone L{zone[0]}-{zone[1]}: {len(layers)} layers with a trained BSF")
if missing:
    print(f"  WARNING: zone layers without a BSF are NOT searched: {missing}")
if not layers:
    raise SystemExit("no trained BSF inside the zone")

data = data_path(cfg, a.data)
rows = read_jsonl(data)
actdir = acts_dir(cfg, data)

# W_U only — load the model, grab the unembedding, release immediately.
g = load_gemma(cfg)
W_U = g.W_U().to(dev)
ln_gain = g.final_norm_weight().to(dev)
del g; torch.cuda.empty_cache()

# C-DLA is defined only for HALLUCINATION samples (a factual sample has no t_wrong).
train_hal = [r for r in rows if r["split"] == "train" and r["label"] == 1]
print(f"attribution over {len(train_hal)} TRAIN-HALLUCINATION samples (train-only: leakage guard)")

# cdla.position: "emit" reads z at the cached state that PRODUCED t_wrong (Eq. 8
# attributes the logit of the emitted token; 02_cache_activations stores the producing
# positions n_p-1 .. n_p+T-2, so acts[l, j] produced gen_ids[j]). "probe" is the old
# behaviour: read at Stage III's probe position.
position = getattr(cfg.cdla, "position", "emit")
if position not in ("emit", "probe"):
    raise ValueError(f"cdla.position must be emit | probe, got {position!r}")
print(f"z read at position={position}")
null_mode = getattr(cfg.cdla, "null_control", "random_pair")
if null_mode not in ("random_pair", None, "none"):
    raise ValueError(f"cdla.null_control must be random_pair | none, got {null_mode!r}")
do_null = null_mode == "random_pair"
sel_gain = ln_gain if cfg.cdla.variant == "ln_folded" else None

G = int(manifest["n_groups"])
S = int(manifest["group_size"])
names = ("raw", "ln_folded") + (("null",) if do_null else ())
accs = {n: CDLAAccumulator(layers, G, device=dev) for n in names}
# Mean contrast vector over the train-hal samples, per variant. P is linear in dv,
# so mean_n P_g^(n) = D_g @ mean_n dv^(n): the proj-mode direction u_g needs only this.
dv_sum = {n: torch.zeros(W_U.shape[1], dtype=torch.float64, device=dev) for n in ("raw", "ln_folded")}
first_layer = True
P_mean = {"raw": {}, "ln_folded": {}}             # layer -> [G, S]
for l in tqdm(layers, desc="layers"):
    codec = BSFCodec.load(manifest["layers"][l], dev, cfg.bsf.verify_sha256)
    assert codec.n_blocks == G and codec.block_size == S, (l, codec.n_blocks, codec.block_size)
    rng = np.random.default_rng(cfg.seed)            # same null pairs at every layer
    for r in train_hal:
        z = np.load(actdir / f"{r['id']}.npz")
        acts = torch.from_numpy(z["acts"]).float()
        j, t_w, t_c = pick_tokens(z["gen_ids"], z["gold_ids"], cfg.cdla.token_rule)
        if position == "emit":
            v = acts[l, j]                       # the state whose logits emitted t_wrong
        else:
            # Old behaviour: the SAME position Stage III's probe will use. A block
            # active at the emitting position may be exactly 0 here, so this ranks
            # blocks by a contrast the probe position never produced.
            v = acts[l].mean(0) if cfg.data.token_position == "mean" else acts[l, -1]
        zc = codec.encode(v)                     # [G, S] raw units
        for name, gain in (("raw", None), ("ln_folded", ln_gain)):
            dv = contrast_vector(W_U, t_w, t_c, gain)
            accs[name].update(l, cdla_block_scores(zc, codec.W_dec_blocks, dv))
            if first_layer:
                dv_sum[name] += dv.double()
        if do_null:
            dv0 = null_contrast_vector(W_U, rng, sel_gain)
            accs["null"].update(l, cdla_block_scores(zc, codec.W_dec_blocks, dv0))
    first_layer = False
    # mean dv is complete after the first layer's pass (same samples at every layer)
    for name in ("raw", "ln_folded"):
        P_mean[name][l] = block_readout(codec.W_dec_blocks,
                                        (dv_sum[name] / max(len(train_hal), 1)).float()).cpu()
    codec.free()

out = {}
for v in names:
    sc = accs[v].all_scores()
    out[v] = {"top100": accs[v].top_k_pooled(cfg.cdla.top_k_blocks, S),
              "concentration": concentration(sc)}
    c = out[v]["concentration"]
    print(f"\n{v}: over {c['n_features']} ever-active of {c['n_features_total']} (layer, block) pairs")
    print(f"    Gini={c['gini']:.3f}  top0.1%={c['top_0.1pct_share']*100:.1f}%  "
          f"top1%={c['top_1pct_share']*100:.1f}%  top10%={c['top_10pct_share']*100:.1f}%")
    print(f"    [incl. never-active zeros: Gini={c['all_features_incl_inactive']['gini']:.3f}"
          f" -- ~1 by block sparsity alone, not evidence]")
print("    (paper, Gemma Scope features: Gini .912, random .414, top0.1% 41.1, top1% 62.5 --"
      " different unit and n, NOT comparable)")

rho = spearmanr(accs["raw"].all_scores(), accs["ln_folded"].all_scores()).statistic
out["spearman_raw_vs_lnfolded"] = float(rho)
print(f"\nSpearman(raw, ln_folded) = {rho:.4f}  (should be ~1; if not, that is a finding)")

sel = out[cfg.cdla.variant]["top100"]
# proj-mode direction per selected block: u_g = unit(D_g @ mean dv) in block coords.
for v in ("raw", "ln_folded"):
    for f in out[v]["top100"]:
        u = P_mean[v][f["layer"]][f["block"]]
        f["contrast_dir"] = (u / u.norm().clamp_min(1e-12)).tolist()

print(f"\ntop-5 blocks ({cfg.cdla.variant}): " +
      ", ".join(f"L{f['layer']}-B{f['block']}" for f in sel[:5]))
out["selected_variant"] = cfg.cdla.variant
out["cdla_position"] = position
out["layers"] = layers
out["zone_layers_without_bsf"] = missing
out["unit"] = "block"
out["block_size"] = S
out["bsf_run"] = manifest.get("run_name")
out["contrast_dir_def"] = ("unit(D_g @ mean_n dv_n) over train-hal samples, selected variant; "
                           "used by probe.features=proj")
if do_null:
    g_obs = out[cfg.cdla.variant]["concentration"]["gini"]
    g_null = out["null"]["concentration"]["gini"]
    out["null_control"] = {"mode": null_mode, "gini_observed": g_obs, "gini_null": g_null,
                           "gini_gap": g_obs - g_null,
                           "min_gini_gap": float(cfg.gates.cdla.min_gini_gap),
                           "informational": True}
    print(f"\nnull control (random token pair): Gini obs={g_obs:.3f} null={g_null:.3f} "
          f"gap={g_obs - g_null:+.3f}")
    if g_obs - g_null < float(cfg.gates.cdla.min_gini_gap):
        print(f"!! NOTE: gap below {cfg.gates.cdla.min_gini_gap}: C-DLA concentrates no more than a "
              "random contrast. Informational only; the run continues.")
out["selected"] = sel
(cfg.paths.results / "stage2_top100.json").write_text(json.dumps(out, indent=2))

log_decision("contrast tokens", f"t_wrong/t_correct via token_rule={cfg.cdla.token_rule}, "
                    f"z read at position={position}")
log_decision("block pooling", f"top-{cfg.cdla.top_k_blocks} (layer, block) pairs pooled across zone layers; "
                    f"probe features={cfg.probe.features}")
