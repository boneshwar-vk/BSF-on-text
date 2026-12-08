#!/usr/bin/env python
"""Check the files from the earlier analysis before any evaluation reads them.
No GPU, no Gemma. One PASS / WARN / FAIL line per check; exit code 1 if anything FAILs.
A WARN is something the evaluation asked about can run without, but that changes what it
does (e.g. no re-judged labels: script 18 then compares the SQuAD-F1 labels only).

    export GS=... OLD=... KLE_OUT=... KLE_RUN=... ID=... OOD=...     # as for run_plan.py
    python scripts/17_check_inputs.py                  # everything
    python scripts/17_check_inputs.py --only repro     # what scripts/18_repro_check.py needs
    python scripts/17_check_inputs.py --only health    # scripts 10 to 12
    python scripts/17_check_inputs.py --only downstream
    python scripts/17_check_inputs.py --only probe
    python scripts/17_check_inputs.py --load           # also load the old run's weights on the CPU

Flags (--gs, --old, --kle-out, --kle-run, --kle-variant, --id, --ood, --hallusae-root)
override the environment variables of the same meaning. KLE_VARIANT is the position the
plan's downstream commands read (default: downstream.variant, `last`): its
resid_<variant>.npy must be there. What is checked: bsf_text/check_inputs.py.

The KLE_RUN check UNPICKLES uncertainty_measures.pkl. Unpickling runs code from the
file: use your own files only.
"""
import argparse
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--only", default=None, choices=["repro", "health", "downstream", "probe"])
p.add_argument("--gs", default=None, help="Gemma Scope variants JSON (env GS)")
p.add_argument("--old", default=None, help="manifest of the earlier BSF run (env OLD)")
p.add_argument("--kle-out", default=None, help="env KLE_OUT")
p.add_argument("--kle-run", default=None, help="env KLE_RUN")
p.add_argument("--kle-variant", default=None,
               help="the cached position the downstream commands read (env KLE_VARIANT; "
                    "default: downstream.variant of the config)")
p.add_argument("--id", default=None, help="in-distribution jsonl (env ID)")
p.add_argument("--ood", default=None, help="transfer jsonl (env OOD)")
p.add_argument("--hallusae-root", default=None,
               help="root of the original run, for its activation caches (env HALLUSAE_ROOT)")
p.add_argument("--layers", default="23,30,35", help="layers the evaluations use")
p.add_argument("--repro-layers", default="23-35", help="layers of the reproduction check")
p.add_argument("--load", action="store_true", help="load the old run's weights on the CPU")
a = p.parse_args()

if a.hallusae_root:                                   # read by load_config
    os.environ["HALLUSAE_ROOT"] = a.hallusae_root

from bsf_text.bsf_train import resolve_layers
from bsf_text.check_inputs import NEEDS, VARIABLES, run_checks
from bsf_text.config import load_config

cfg = load_config(a.config)
values = {"GS": a.gs, "OLD": a.old, "KLE_OUT": a.kle_out, "KLE_RUN": a.kle_run, "ID": a.id,
          "OOD": a.ood, "KLE_VARIANT": a.kle_variant}
values = {k: v or os.environ.get(k) for k, v in values.items()}
n_layers = int(cfg.activations.n_layers)
repro = a.only in (None, "repro")                     # the 13 layers are needed only there
rep = run_checks(values, cfg, a.only, resolve_layers(a.layers, n_layers),
                 resolve_layers(a.repro_layers, n_layers) if repro else None, a.load)
need = NEEDS[a.only] if a.only else VARIABLES
print(f"checking {', '.join(need)}" + (f" (--only {a.only})" if a.only else "")
      + f"; activation caches: this repo's artifacts/acts, else HALLUSAE_ROOT "
        f"({'set' if os.environ.get('HALLUSAE_ROOT') else 'not set: the config default'})")
print(rep.text())
bad, warned = rep.failed, rep.warned
print(f"\n{len(rep.lines) - len(bad) - len(warned)} passed, {len(warned)} warned, {len(bad)} failed")
sys.exit(1 if bad else 0)
