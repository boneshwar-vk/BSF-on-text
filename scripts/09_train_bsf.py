#!/usr/bin/env python
"""Train one Goodfire BSF per Gemma-2-9B layer on GENERIC text (new; replaces the
Gemma Scope download). Writes

    artifacts/bsf/<run>/run_config.json
    artifacts/bsf/<run>/layer_XX/{bsf.safetensors, bsf_config.json, train_log.jsonl, eval.json}
    results/bsf_variants.json            (manifest; updated atomically after each layer)

Run order: 00 --part model -> 09 (this) -> 00 --part bsf -> 03 -> 04 -> 05 -> 06.

--layers all (default) is what Stage I's consecutive-layer growth rate needs; it is
also the expensive option (~85-125 GPU-h in total at 200M tokens/layer, README). Cheaper:
--pilot (G=8192, 50M tokens), --layers paper / stride4+paper / smoke together with
stage1.zone_mode original | paper | fixed.

Optimisation flags (defaults = the config = the old recipe): --seed, --lr, --batch-size,
--schedule, --lr-end, --warmup-steps, --recipe paper, --auxk [--auxk-k --auxk-alpha
--auxk-select --auxk-batch-frac], --dead-track, --dead-window-tokens, --eval-every,
--variant relu_topk, --min-free-gb, --train-device, --trim-gemma.
The flags are defined in bsf_text/train_cli.py; the named runs of the experiment plan
are in configs/plan/presets.yaml (scripts/run_plan.py prints the commands).

Holds Gemma AND layers_per_pass BSFs on the GPU at once, deliberately breaking the
"never co-resident" habit of 02 (disk caching 200M tokens x 42 layers is ~60 TB).
Resumable: rerunning skips finished layers and resumes a group from its ckpt.pt.

GPU memory: an estimate is printed before anything is loaded (bsf_text/memory.py; also
with --dry-run). If the GPU runs out of memory the script prints what can be done and
exits with code 12. --train-device cuda:1 puts the dictionaries on a second card;
--trim-gemma parks the layers of Gemma that are never run on the CPU. Neither changes a
number, and neither is stored with the run: a run can be resumed with or without them.
"""
import json, subprocess, time
from pathlib import Path

import yaml

from bsf_text.config import load_config, log_decision
from bsf_text.seeds import seed_everything
from bsf_text.bsf import load_manifest, check_manifest_compatible
from bsf_text.bsf_train import (resolve_layers, assert_generic_dataset, is_done,
                                layer_dir, train_group, manifest_meta, train_opts, OOM_ERRORS)
from bsf_text.train_cli import build_parser, apply_overrides, layer_groups
from bsf_text.auxk import auxk_options
from bsf_text.memory import OOM_EXIT_CODE, describe, group_estimate, oom_message
from bsf_text.runtime import is_auto

a = build_parser().parse_args()

cfg = load_config(a.config)
# CLI overrides are applied to cfg so the trainer and the manifest agree. The seed is
# set after them: --seed must reach the initialisation.
run_name, manifest_path = apply_overrides(cfg, a)
seed_everything(cfg.seed)
b, t = cfg.bsf, cfg.bsf.train
opts = train_opts(b, t)

# HARD RULE: the dictionary never sees the evaluation corpora.
assert_generic_dataset(t.dataset, getattr(t, "dataset_config", None))

orig = cfg.paths.hallusae_root / "results" / "stage1.json"
orig_zone = json.loads(orig.read_text())["zone"] if orig.exists() else None
layers = resolve_layers(a.layers or t.layers, cfg.activations.n_layers, orig_zone)
run_dir = cfg.paths.bsf / run_name
todo = [l for l in layers if a.overwrite or not is_done(run_dir, l)]
k = max(1, int(t.layers_per_pass))
groups = layer_groups(layers, todo, k)             # stable across reruns, see train_cli
tokens = int(t.tokens_per_layer)
steps = max(1, tokens // int(t.batch_size))

print(f"run {run_name}: {b.variant} G={b.n_groups} S={b.group_size} l0={b.l0} "
      f"(G*S={int(b.n_groups) * int(b.group_size):,} latent dims)")
print(f"corpus {t.dataset} [{getattr(t, 'dataset_config', None)}] ctx={t.ctx}, "
      f"{tokens:,} tokens/layer = {steps:,} steps of {t.batch_size}")
print(f"layers ({len(layers)}): {layers}")
print(f"to train ({len(todo)}): {todo}  in {len(groups)} group(s) of <= {k}")
ax = auxk_options(b, t)
print(f"seed {cfg.seed}  lr {opts['lr']:g}  schedule {opts['schedule']}"
      + (f" (warm-up {opts['warmup_steps']} steps, end {opts['lr_end']:g})"
         if opts["schedule"] == "cosine" else f" (warm-up {opts['warmup']:g} of the run)")
      + f"  dead_track {opts['dead_track']}  auxk "
      + (f"on (select {ax['select']}, k {ax['k']} blocks, alpha {ax['alpha']:.4g}"
         + (f", aux term on {ax['batch_frac']:g} of each batch" if ax["batch_frac"] < 1 else "") + ")"
         if ax["enabled"] else "off")
      + ("  every block counts as dead (memory test)" if opts["dead_window_tokens"] < 0 else "")
      + (f"  every block counts as dead from step {t.all_dead_from_step} (memory test)"
         if getattr(t, "all_dead_from_step", None) else ""))
# The estimate is pure arithmetic: also printed by --dry-run. It is made for the group
# that needs most: the layers actually trained together (not layers_per_pass if fewer
# are left) and, with --trim-gemma, the deepest layer, above which least can be parked.
est = group_estimate(cfg, groups or layer_groups(layers, layers, k))
print(describe(est))
print(f"devices: Gemma on cuda:0, the dictionaries on {t.device}"
      + ("; --trim-gemma on" if getattr(t, "trim_gemma", False) else ""))
print(f"preflight: min_free_gb = {t.min_free_gb}"
      + ("" if is_auto(t.min_free_gb) else " (a fixed threshold; `auto` uses the estimate above)"))
print(f"manifest -> {manifest_path}")
# Fail now, not after hours of training, if the manifest belongs to another run.
check_manifest_compatible(manifest_path, manifest_meta(cfg, run_name, t, tokens))
if a.dry_run:
    raise SystemExit(0)
if not todo:
    print("nothing to do (all requested layers finished; --overwrite to retrain)")
    raise SystemExit(0)

from bsf_text.runtime import card_gib, preflight
from bsf_text.model import load_gemma

preflight(t.min_free_gb, 0, estimate=est, train_device=t.device)
run_dir.mkdir(parents=True, exist_ok=True)
try:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cfg.paths.root,
                            capture_output=True, text=True).stdout.strip() or None
except OSError:
    commit = None
cfg_raw = yaml.safe_load(open(a.config or cfg.paths.root / "configs" / "default.yaml"))
(run_dir / "run_config.json").write_text(json.dumps({
    "argv": vars(a), "run_name": run_name, "layers": layers, "git_commit": commit,
    "effective": {"variant": b.variant, "n_groups": int(b.n_groups), "group_size": int(b.group_size),
                  "l0": int(b.l0), "tokens_per_layer": tokens, "dataset": t.dataset,
                  "dataset_config": getattr(t, "dataset_config", None),
                  "layers_per_pass": k, "manifest": str(manifest_path),
                  "seed": int(cfg.seed), "train_opts": opts},
    "config_file": cfg_raw, "seed": cfg.seed,
    "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2, default=str))

if a.overwrite:
    for l in todo:
        for f in ("ckpt.pt", "train_log.jsonl"):
            (layer_dir(run_dir, l) / f).unlink(missing_ok=True)

g = load_gemma(cfg)                                    # eager attention, asserted in load_gemma
g.model.requires_grad_(False)
try:
    for gi, grp in enumerate(groups):
        print(f"\n=== group {gi + 1}/{len(groups)}: layers {grp} ===")
        train_group(g, grp, cfg, t, run_dir, run_name, tokens, manifest_path,
                    resume=not a.overwrite, max_steps=a.max_steps)
except OOM_ERRORS as e:
    # No traceback: say what happened and what can be done, and leave with a code of its
    # own, so that scripts/run_plan.py can tell "out of memory" from any other failure.
    print(f"\nOUT OF MEMORY on the GPU: {str(e).splitlines()[0][:300]}")
    print(oom_message(est, card_gib(t.device)))
    raise SystemExit(OOM_EXIT_CODE)

done = [l for l in layers if is_done(run_dir, l)]
print(f"\nfinished layers: {done}")
if done:
    m = load_manifest(manifest_path)
    log_decision("BSF", f"run {run_name}: {b.variant} G={b.n_groups} S={b.group_size} l0={b.l0}, "
                        f"{tokens:,} tokens/layer of {t.dataset}; layers {sorted(m['layers'])}")
