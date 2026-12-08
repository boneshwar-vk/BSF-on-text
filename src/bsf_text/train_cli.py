"""Command line of scripts/09_train_bsf.py, importable so run-plan presets can be tested.

`apply_overrides` writes every flag into `cfg`, so the trainer, the checkpoint, the
manifest and run_config.json all see the same values.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from types import SimpleNamespace

from .bsf import VARIANTS, resolve_path, variant_name

# --recipe paper: learning rate, schedule, warm-up and batch size of the BSF paper.
# NOT the full paper recipe: the decoder constraint, the encoder init and the QR
# interval of the vendored code are unchanged (README, "Limits").
RECIPES = {"paper": {"lr": 1e-4, "lr_end": 1e-5, "schedule": "cosine", "warmup_steps": 2000,
                     "batch_size": 8192}}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--layers", default=None,
                   help="all | paper | original_zone | stride4+paper | smoke | '23-35,40' (default: config)")
    p.add_argument("--layers-per-pass", type=int, default=None)
    p.add_argument("--tokens", type=float, default=None, help="tokens per layer (e.g. 2e8)")
    p.add_argument("--run-name", default=None)
    p.add_argument("--manifest", default=None, help="default: bsf.manifest (pilot: *_pilot.json)")
    p.add_argument("--variant", default=None, choices=sorted(VARIANTS))
    p.add_argument("--n-groups", type=int, default=None)
    p.add_argument("--group-size", type=int, default=None)
    p.add_argument("--l0", type=int, default=None)
    p.add_argument("--dataset", default=None)
    p.add_argument("--dataset-config", default=None)
    p.add_argument("--pilot", action="store_true", help="G=8192, 50M tokens/layer (bsf.train.pilot)")
    p.add_argument("--overwrite", action="store_true", help="retrain finished layers, ignore ckpt.pt")
    p.add_argument("--max-steps", type=int, default=None, help="debug: stop each group after N steps")
    p.add_argument("--dry-run", action="store_true", help="print the plan; load nothing")
    # ---- optimisation (all default to the config, i.e. to the old behaviour)
    p.add_argument("--seed", type=int, default=None,
                   help="initialisation and shuffle order; also makes each layer's "
                        "initialisation a function of (seed, layer) only")
    p.add_argument("--recipe", default=None, choices=["default"] + sorted(RECIPES),
                   help="paper: lr 1e-4 -> 1e-5 cosine, 2000 warm-up steps, batch 8192. "
                        "Applied first; single flags override it")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--schedule", default=None, choices=["onecycle", "cosine"])
    p.add_argument("--lr-end", type=float, default=None, help="cosine: final learning rate")
    p.add_argument("--warmup-steps", type=int, default=None, help="cosine: linear warm-up steps")
    p.add_argument("--auxk", action="store_true", help="auxiliary dead-block loss (auxk.py)")
    p.add_argument("--auxk-k", type=int, default=None, help="aux BLOCKS (default max(l0, 512 // S))")
    p.add_argument("--auxk-alpha", type=float, default=None,
                   help="aux weight (default 1 / (l0 * group_size) = 1 / active coordinates; "
                        "the BSF paper's 1/l in blocks is --auxk-alpha <1/l0>)")
    p.add_argument("--auxk-select", default=None, choices=["dead", "runner_up"])
    p.add_argument("--auxk-batch-frac", type=float, default=None,
                   help="in (0, 1], default 1: compute the aux term on the first ceil(F * batch) "
                        "rows only (same formula, unbiased, noisier). Lowers AuxK memory, down "
                        "to a floor that does not depend on F; the main loss keeps the whole batch")
    p.add_argument("--dead-track", default=None, choices=["sampled", "exact"],
                   help="exact: fired blocks recorded on every step (forced by --auxk)")
    p.add_argument("--dead-window-tokens", type=float, default=None,
                   help="a block is dead if it has not fired in this many tokens. -1: every "
                        "block counts as dead on every step (memory test only: the upper "
                        "bound of what AuxK can allocate); 0: the blocks that did not fire "
                        "on the previous step")
    p.add_argument("--all-dead-from-step", type=int, default=None,
                   help="memory check only: from this step on every block counts as dead; "
                        "before it the normal window applies. One run then logs the peak "
                        "without and with AuxK at work (the group m presets use 31)")
    p.add_argument("--train-device", default=None,
                   help="device of the dictionaries, e.g. cuda:1 (default: bsf.train.device). "
                        "Gemma stays on cuda:0. No number changes")
    p.add_argument("--trim-gemma", action="store_true",
                   help="while a group trains, keep Gemma's layers above the deepest trained "
                        "layer (and the final norm) on the CPU. They are never run: no number "
                        "changes. Frees about 0.37 GiB per layer")
    p.add_argument("--min-free-gb", default=None,
                   help="auto | NUMBER in GiB (default: bsf.train.min_free_gb). auto: estimate "
                        "the need from the run's shape, refuse only if Gemma and the parameters "
                        "cannot fit, warn otherwise. A number: refuse below it, as before")
    p.add_argument("--eval-every", type=int, default=None, help="held-out nMSE every N steps")
    return p


def layer_groups(layers, todo, k) -> list:
    """Groups of at most k layers that share one Gemma forward.

    The groups are cut from ALL requested layers and the finished ones are dropped
    afterwards, so a rerun keeps the partners of the first run. Cutting the unfinished
    layers afresh would, after a crash between the finalisation of two layers of a group,
    pair a layer that has a checkpoint with one that has none, and train_group refuses
    that ("partial checkpoints"). A fresh run gets the same groups either way.
    """
    k = max(1, int(k))
    layers, todo = list(layers), set(todo)
    groups = [[l for l in layers[i:i + k] if l in todo] for i in range(0, len(layers), k)]
    return [g for g in groups if g]


def apply_overrides(cfg, a):
    """Mutate cfg.bsf / cfg.bsf.train / cfg.seed from the parsed flags.

    Returns (run_name, manifest_path).
    """
    b, t = cfg.bsf, cfg.bsf.train
    if a.pilot:
        b.n_groups = int(t.pilot.n_groups)
        t.tokens_per_layer = int(t.pilot.tokens_per_layer)
    for attr, val in (("variant", a.variant), ("n_groups", a.n_groups),
                      ("group_size", a.group_size), ("l0", a.l0)):
        if val is not None:
            setattr(b, attr, val)
    b.variant = variant_name(b.variant)
    if a.tokens is not None:
        t.tokens_per_layer = int(a.tokens)
    if a.dataset is not None:
        t.dataset = a.dataset
    if a.dataset_config is not None:
        t.dataset_config = a.dataset_config
    if a.layers_per_pass is not None:
        t.layers_per_pass = a.layers_per_pass

    if a.seed is not None:
        cfg.seed = int(a.seed)
        # With an explicit seed, each layer's initialisation is drawn from (seed, layer),
        # so it does not depend on the grouping of layers or on a resume. Without --seed
        # the old behaviour is kept.
        t.seed_per_layer = True
    for k, v in RECIPES.get(a.recipe or "default", {}).items():
        setattr(t, k, v)
    for attr, val in (("lr", a.lr), ("batch_size", a.batch_size), ("schedule", a.schedule),
                      ("lr_end", a.lr_end), ("warmup_steps", a.warmup_steps),
                      ("dead_track", a.dead_track), ("eval_every", a.eval_every)):
        if val is not None:
            setattr(t, attr, val)
    if a.dead_window_tokens is not None:
        t.dead_window_tokens = int(a.dead_window_tokens)
    ax = getattr(t, "auxk", None)
    if ax is None:
        ax = t.auxk = SimpleNamespace(enabled=False, k=None, alpha=None, select="dead")
    if a.auxk:
        ax.enabled = True
    if getattr(a, "min_free_gb", None) is not None:
        t.min_free_gb = a.min_free_gb
    if getattr(a, "train_device", None) is not None:
        t.device = str(a.train_device)
    if getattr(a, "trim_gemma", False):
        t.trim_gemma = True
    if getattr(a, "all_dead_from_step", None) is not None:
        if int(a.all_dead_from_step) < 1:
            raise ValueError("--all-dead-from-step must be at least 1")
        t.all_dead_from_step = int(a.all_dead_from_step)
    for attr, val in (("k", a.auxk_k), ("alpha", a.auxk_alpha), ("select", a.auxk_select),
                      ("batch_frac", getattr(a, "auxk_batch_frac", None))):
        if val is not None:
            setattr(ax, attr, val)

    # add the _pilot suffix only once: a config may already point at the pilot manifest
    run_name = a.run_name or (b.run_name + ("_pilot" if a.pilot and not
                                             str(b.run_name).endswith("_pilot") else ""))
    m = str(b.manifest)
    manifest_path = resolve_path(a.manifest or (
        m.replace(".json", "_pilot.json") if a.pilot and not m.endswith("_pilot.json") else m))
    return run_name, Path(manifest_path)
