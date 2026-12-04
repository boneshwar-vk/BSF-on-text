#!/usr/bin/env python
"""GATE 1+2, split in two parts because the BSFs have to be trained in between.

  --part model   BEFORE 09_train_bsf.py. Gemma-2-9B load + architecture asserts,
                 greedy generation, activation capture. Saves the captured
                 resid_post to artifacts/smoke_acts.npz for --part bsf. ~10 min.
  --part bsf     AFTER 09_train_bsf.py. For a few trained layers: nMSE, block L0
                 (== l0 for TopK variants), dead-block fraction (trainer eval.json)
                 and exact additivity of decode and of the per-block C-DLA.
                 Activations: --data <jsonl> (cached answer tokens via acts_dir) or
                 the smoke_acts.npz written by --part model.

hallusae's GATE 1 (Gemma Scope bucket anchors) is gone, and GATE 2's L0 in [20,45]
is replaced by gates.smoke (config).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
from bsf_text.config import load_config, log_decision, acts_dir, data_path
from bsf_text.seeds import seed_everything
from bsf_text.runtime import preflight
from bsf_text.bsf import BSFCodec, load_manifest, manifest_layers, TOPK_VARIANTS
from bsf_text.featurizers import public_path
from bsf_text.stage2_cdla import cdla_block_scores
from bsf_text.data.build import read_jsonl

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--part", choices=["model", "bsf"], required=True)
p.add_argument("--limit", type=int, default=8, help="--part bsf --data: samples to use")
p.add_argument("--data", default=None, help="--part bsf: jsonl whose cached acts to use")
p.add_argument("--layers", default="23,30,35", help="--part bsf: layers to check ('all' = every trained)")
p.add_argument("--manifest", default=None,
               help="--part bsf: manifest of the run to check, e.g. results/manifests/b_bsf_s4.json "
                    "(default: bsf.manifest of the config)")
a = p.parse_args()

cfg = load_config(a.config)
seed_everything(cfg.seed)
out_path = cfg.paths.results / "smoke_test.json"
report_all = json.loads(out_path.read_text()) if out_path.exists() else {}
smoke_acts = cfg.paths.artifacts / "smoke_acts.npz"

if a.part == "model":
    from bsf_text.model import load_gemma, build_prompt
    preflight(cfg.runtime.min_free_gb, 0)

    print("\n=== 1. Gemma-2-9B load + architecture assertions ===")
    g = load_gemma(cfg)
    W_U = g.W_U()
    print(f"  lm_head.weight {tuple(W_U.shape)}  tied={g.model.config.tie_word_embeddings}")
    print(f"  attn_impl={g.model.config._attn_implementation}  softcap={g.model.config.final_logit_softcapping}")

    print("\n=== 2. Greedy generation ===")
    qs = ["What is the tallest mountain in the world?", "Who painted the Mona Lisa?"]
    prompts = [build_prompt(q, n_shot=cfg.model.n_shot) for q in qs]
    for q, o in zip(qs, g.generate(prompts, cfg.model.max_new_tokens)):
        print(f"  Q: {q}\n  A: {o.strip().splitlines()[0] if o.strip() else '<empty>'}")

    print("\n=== 3. Activation capture ===")
    acts, ids = g.resid_post(prompts[0], " Mount Everest", cfg.activations.max_answer_tokens)
    print(f"  resid_post {tuple(acts.shape)}  (expect [42, T, 3584])")
    assert acts.shape[0] == 42 and acts.shape[2] == 3584
    np.savez_compressed(smoke_acts, acts=acts.numpy().astype(np.float16), ids=ids.numpy())
    report_all["model"] = {"acts_shape": list(acts.shape),
                           "attn_impl": g.model.config._attn_implementation}
    out_path.write_text(json.dumps(report_all, indent=2))
    print(f"\n  saved {smoke_acts} for --part bsf")
    print("\nMODEL SMOKE TEST PASSED — next: scripts/09_train_bsf.py, then --part bsf")
    sys.exit(0)

# ------------------------------------------------------------------ part bsf
dev = cfg.bsf.device
if str(dev).startswith("cuda"):
    preflight(cfg.runtime.min_free_gb, 0)
manifest = load_manifest(a.manifest or cfg.bsf.manifest)
trained = manifest_layers(manifest)
want = trained if a.layers == "all" else [int(x) for x in a.layers.split(",")]
layers = [l for l in want if l in trained]
if not layers:
    sys.exit(f"FAIL: none of {want} has a trained BSF (trained: {trained})")
print(f"BSF run {manifest.get('run_name')}: {manifest['variant']} G={manifest['n_groups']} "
      f"S={manifest['group_size']} l0={manifest['l0']}; checking layers {layers}")

if a.data:
    dp = data_path(cfg, a.data)
    d = acts_dir(cfg, dp)
    rows = read_jsonl(dp)[: a.limit]
    # results/smoke_test.json stores `src`: repo-relative or file name only, never a home directory
    src = f"{len(rows)} cached samples from {public_path(d)}, all answer tokens"
    stacks = [np.load(d / f"{r['id']}.npz")["acts"] for r in rows]      # [42, T_i, 3584]
    get = lambda l: torch.from_numpy(np.concatenate([s[l] for s in stacks])).float()
elif smoke_acts.exists():
    acts = np.load(smoke_acts)["acts"]
    src = f"{public_path(smoke_acts)} ({acts.shape[1]} answer tokens)"
    get = lambda l: torch.from_numpy(acts[l]).float()
else:
    sys.exit("no activations: pass --data <jsonl> or run --part model first")
print(f"activations: {src}")

g_smoke = cfg.gates.smoke
l0 = int(manifest["l0"])
if getattr(g_smoke, "l0_blocks", None):
    l0_lo, l0_hi = map(float, g_smoke.l0_blocks)
elif manifest["variant"] == "relu_topk":
    l0_lo, l0_hi = 0.5 * l0, l0 + 1e-6                # at most l0: a selected unit can be 0
elif manifest["variant"] in TOPK_VARIANTS:
    l0_lo, l0_hi = l0 - 1e-6, l0 + 1e-6               # TopK: exactly l0 by construction
else:
    l0_lo, l0_hi = l0 / 2, l0 * 2
nmse_max, dead_max = float(g_smoke.nmse_max), float(g_smoke.dead_frac_max)

print("\n=== GATE 2 (BSF): reconstruction, block L0, dead blocks, additivity ===")
gen = torch.Generator().manual_seed(cfg.seed)
report, bad = {}, []
for l in layers:
    entry = manifest["layers"][l]
    codec = BSFCodec.load(entry, dev, cfg.bsf.verify_sha256)
    x = get(l).to(dev)
    z, xh = codec.forward(x)
    mse = torch.mean((x - xh) ** 2).item()
    var = torch.var(x).item()
    fvu = ((x - xh).pow(2).sum() / (x - x.mean(0)).pow(2).sum().clamp_min(1e-12)).item()
    nb = codec.block_norms(z)
    l0_blocks = (nb > 0).float().sum(-1).mean().item()
    l0_coords = (z != 0).float().sum((-1, -2)).mean().item()
    # additivity: decode == sum_g z_g D_g + b, and sum_g C_g == (x_hat - b) . dv
    # (b = codec.b_dec: mu for the BSF variants, mu + learned pre-bias for relu_topk)
    man = torch.einsum("ngs,gsd->nd", z, codec.W_dec_blocks) + codec.b_dec
    add_err = ((man - xh).abs().max() / xh.abs().max().clamp_min(1e-12)).item()
    dv = torch.randn(codec.d_model, generator=gen).to(dev)
    C = cdla_block_scores(z, codec.W_dec_blocks, dv)          # [N, G] (P broadcasts over N)
    lhs, rhs = C.sum(-1), (xh - codec.b_dec) @ dv
    cdla_err = ((lhs - rhs).abs().max() / rhs.abs().max().clamp_min(1e-12)).item()
    # _abs_dir: set by load_manifest when the manifest belongs to another repo root
    ev_path = Path(entry.get("_abs_dir") or cfg.paths.root / entry["dir"]) / "eval.json"
    ev = json.loads(ev_path.read_text()) if ev_path.exists() else {}
    # the 10M-token training window, not the 65k-token held-out slice: at G=32768, l0=8
    # a live but rare block fires only ~16 times in 65k tokens and would look dead
    dead = ev.get("dead_frac_train_window", ev.get("dead_frac", entry.get("dead_frac")))
    print(f"  L{l}: MSE={mse:.5f}  norm_MSE={mse/var:.5f}  FVU={fvu:.4f}  L0={l0_blocks:.2f} blocks "
          f"({l0_coords:.1f} coords)  dead={dead}  heldout_nMSE={ev.get('nmse')}  "
          f"decode_err={add_err:.1e}  cdla_err={cdla_err:.1e}")
    report[l] = {"mse": mse, "normalized_mse": mse / var, "fvu": fvu, "l0_blocks": l0_blocks,
                 "l0_coords": l0_coords, "dead_frac": dead, "heldout": ev,
                 "decode_additivity_rel_err": add_err, "cdla_additivity_rel_err": cdla_err}
    why = []
    # gate on FVU (residual vs per-dimension variance). mse/var uses the flattened
    # variance, which includes the spread of per-dimension means and is far more lenient
    # on Gemma's massive-activation dimensions.
    if fvu > nmse_max:
        why.append(f"FVU {fvu:.3f} > {nmse_max}")
    if not (l0_lo <= l0_blocks <= l0_hi):
        why.append(f"L0 {l0_blocks:.2f} not in [{l0_lo:.2f}, {l0_hi:.2f}]")
    if dead is not None and dead > dead_max:
        why.append(f"dead {dead:.3f} > {dead_max}")
    if add_err > 1e-4 or cdla_err > 1e-3:
        why.append("additivity broken")
    if why:
        bad.append((l, why))
    codec.free()

report_all["bsf"] = {"run": manifest.get("run_name"), "source": src, "layers": report,
                     "gates": {"nmse_max": nmse_max, "l0_blocks": [l0_lo, l0_hi],
                               "dead_frac_max": dead_max}}
out_path.write_text(json.dumps(report_all, indent=2))
if bad:
    sys.exit(f"FAIL GATE 2 (BSF): {bad}")
print("\n  NOTE: judge reconstruction on normalized_mse (MSE / Var(x)); raw resid_post MSE")
print("  is O(1-100) because residual norms grow with depth. hallusae's Gemma Scope SAEs")
print("  measured 0.12-0.14 here; a freshly trained BSF is gated at gates.smoke.nmse_max.")
log_decision("smoke test", f"BSF run {manifest.get('run_name')} ({manifest['variant']}, G={manifest['n_groups']}, "
                     f"S={manifest['group_size']}, l0={l0}) passed smoke gates at L{layers}")
print("\nBSF SMOKE TEST PASSED — proceed to 03_run_stage1.py")
