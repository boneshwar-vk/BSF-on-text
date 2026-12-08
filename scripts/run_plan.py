#!/usr/bin/env python
"""Print (default) or run (--execute) the commands of the experiment plan.

    python scripts/run_plan.py --list                     # every preset and evaluation
    python scripts/run_plan.py --group a                  # commands of group a
    python scripts/run_plan.py --preset b_topk_s1 --execute
    python scripts/run_plan.py --group b,c,d,e --recipe paper
    python scripts/run_plan.py --group g --include-optional --recipe paper
    python scripts/run_plan.py --markdown                 # the README table
    python scripts/run_plan.py --memory-markdown          # the README table of memory estimates
    python scripts/run_plan.py --group a --dry-run --execute   # check the commands, load nothing
    python scripts/run_plan.py --group m --execute        # memory checks, then a table of the peaks
    python scripts/run_plan.py --preset b_topk_s1 --preset b_bsf_s4 --layers 30 --execute

Presets are in configs/plan/presets.yaml. GPU-hours are planning estimates. Optional
presets are skipped unless --include-optional (or named with --preset). ${NAME} in a
command is read from the environment; with --execute an unset one stops the run before
anything starts. ${NAME:-default} uses `default` when NAME is not set (KLE_VARIANT).

Options that change the commands (shown when printing, used when running):
  --recipe paper         `--recipe paper` for the training runs of groups b-e, g and m
  --layers 30            train only these layers of the selected TRAINING presets. The run
                         name stays, so the same preset without --layers adds the others later
  --train-device cuda:1  the dictionaries on a second card (every training preset). No
                         number changes
  --trim-gemma           park the layers of Gemma that are never run on the CPU (every
                         training preset). No number changes
  --auxk-batch-frac F    for every selected AuxK training preset, the memory checks included
  --batch-size N         for every selected training preset that does not set one itself
  --min-free-gb X        the preflight threshold of the training runs (auto | GiB)
  --config PATH          for every script that takes --config
  --max-loaded N         for the evaluation scripts that take it (10 and 12): at most N
                         dictionaries on the GPU at a time
--auxk-batch-frac and --batch-size change numbers: runs that are compared with each other
must be trained with the same values (README, "GPU memory").

Group m holds the memory checks: 60 steps per full-size shape, the first 30 normal, the
last 30 with every block counted as dead. `--group m --execute` runs every check even if
one fails, then prints a table of the measured peaks with a status per check (OK, OUT OF
MEMORY, FAILED) and the command that deletes what the checks left behind. The exit code
is 1 if a check did not end OK.
"""
import argparse
import os
import subprocess
import sys
import time

from bsf_text.config import REPO_ROOT
from bsf_text.plan import (check_options, cleanup_command, load_plan, memory_summary, memory_table,
                           placeholder_defaults, placeholders, select, split_totals, substitute,
                           table, to_markdown)

p = argparse.ArgumentParser()
p.add_argument("--plan", default=None, help="default: configs/plan/presets.yaml")
p.add_argument("--list", action="store_true", help="table of everything, optional runs included")
p.add_argument("--group", default=None, help="comma-separated groups, e.g. a,b")
p.add_argument("--preset", action="append", default=[], help="a preset or evaluation name (repeat)")
p.add_argument("--execute", action="store_true", help="run the commands in order")
p.add_argument("--dry-run", action="store_true",
               help="add --dry-run to every training command (prints its plan, loads nothing)")
p.add_argument("--include-optional", action="store_true")
p.add_argument("--recipe", default=None, choices=["default", "paper"])
p.add_argument("--layers", default=None,
               help="override the layers of the selected training presets, e.g. 30")
p.add_argument("--auxk-batch-frac", type=float, default=None,
               help="append --auxk-batch-frac to every AuxK training preset")
p.add_argument("--batch-size", type=int, default=None,
               help="append --batch-size to every training preset that does not set one")
p.add_argument("--train-device", default=None,
               help="append --train-device to every training preset, e.g. cuda:1")
p.add_argument("--trim-gemma", action="store_true",
               help="append --trim-gemma to every training preset")
p.add_argument("--min-free-gb", default=None, help="append --min-free-gb to every training preset")
p.add_argument("--config", default=None, help="append --config to every script that takes it")
p.add_argument("--max-loaded", type=int, default=None,
               help="append --max-loaded to the evaluation scripts that take it")
p.add_argument("--markdown", action="store_true")
p.add_argument("--memory-markdown", action="store_true",
               help="print the README table of GPU memory estimates and stop")
a = p.parse_args()

plan = load_plan(a.plan)
if a.memory_markdown:
    from bsf_text.plan import memory_markdown
    print(memory_markdown(plan))
    sys.exit(0)
rows = table(plan, a.recipe, a.layers, a.auxk_batch_frac, a.config, a.min_free_gb, a.max_loaded,
             a.train_device, a.trim_gemma, a.batch_size)
groups = [g.strip() for g in a.group.split(",")] if a.group else None
rows = select(rows, groups, a.preset, a.include_optional or a.list)
if a.dry_run:
    rows = [dict(r, cmd=r["cmd"] + ["--dry-run"]) for r in rows if r["kind"] == "train"]

if a.markdown:
    print(to_markdown(rows))
    sys.exit(0)
if a.layers is not None:
    hit = [r["name"] for r in rows if r["kind"] == "train" and not r["check"]]
    print(f"NOTE: --layers {a.layers} replaces the layers of {hit or 'no selected preset'}. The run "
          "names are unchanged: run the same presets without --layers later to add the other "
          "layers (finished layers are skipped; with --seed the weights do not depend on the order).\n")
if a.list:
    print(f"{'name':22s} {'grp':3s} {'kind':5s} {'layers':14s} {'tokens':>7s} {'atoms':>8s} {'GPU-h':>6s}")
    for r in rows:
        tok = "" if r["tokens"] is None else f"{r['tokens'] / 1e6:g}M"
        atoms = "" if r["atoms"] is None else f"{r['atoms']:,}"
        print(f"{r['name']:22s} {r['group']:3s} {r['kind']:5s} {r['layers']:14s} {tok:>7s} "
              f"{atoms:>8s} {r['gpu_h']:6.1f}" + ("  (optional)" if r["optional"] else "")
              + ("  (check)" if r["check"] else ""))
else:
    for r in rows:
        print(f"# {r['name']}  [{r['group']}]  ~{r['gpu_h']:.1f} GPU-h"
              + ("  (optional)" if r["optional"] else "") + ("  (memory check)" if r["check"] else ""))
        print(" ".join(r["cmd"]) + "\n")
for label, tot in split_totals(rows):
    print(f"{label}: " + ", ".join(f"{g} {h:.1f}" for g, h in sorted(tot.items()))
          + f"; total {sum(tot.values()):.1f}")
defaults = {}
for r in rows:
    defaults.update(placeholder_defaults(r["cmd"]))
for n, d in sorted(defaults.items()):
    print(f"{n} = {os.environ.get(n) or d}" + ("" if os.environ.get(n) else " (default; set it in the environment to change)"))

if a.execute:
    try:                                      # every placeholder is checked before anything starts
        cmds = [substitute(r["cmd"], os.environ) for r in rows]
    except KeyError as e:
        sys.exit(f"not started: {e.args[0]} "
                 f"(needed: {sorted({n for r in rows for n in placeholders(r['cmd'])})})")
    codes, started = {}, {}
    for r, cmd in zip(rows, cmds):
        print(f"\n=== {r['name']} ===\n{' '.join(cmd)}", flush=True)
        started[r["name"]] = time.time()
        # a memory check may fail (that is what it is for): go on to the next one
        done = subprocess.run([sys.executable] + cmd[1:], check=not r["check"], cwd=REPO_ROOT)
        codes[r["name"]] = done.returncode
        if done.returncode:
            print(f"=== {r['name']} ended with exit code {done.returncode}; going on ===", flush=True)
    checks = [r["name"] for r in rows if r["check"]]
    if checks and not a.dry_run:
        print("\n=== memory checks: what was measured ===")
        print("Peaks are of the whole process, in GiB (what nvidia-smi shows as MiB / 1024), "
              "allocated / reserved; compare the reserved figure with the card. \"before "
              "AuxK\": steps 1 to 30, nothing dead. \"every block dead\": steps 31 to 60, the "
              "most AuxK can allocate.")
        print(memory_table(memory_summary(checks, REPO_ROOT / "artifacts" / "bsf", codes,
                                          {r["name"]: check_options(r["cmd"]) for r in rows}, started)))
        print("\nDelete what the checks left behind (a checkpoint each):\n  " + cleanup_command(checks))
    if any(codes.values()):
        sys.exit(1)
