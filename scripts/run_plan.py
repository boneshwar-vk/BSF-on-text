#!/usr/bin/env python
"""Print (default) or run (--execute) the commands of the experiment plan.

    python scripts/run_plan.py --list                     # every preset and evaluation
    python scripts/run_plan.py --group a                  # commands of group a
    python scripts/run_plan.py --preset b_topk_s1 --execute
    python scripts/run_plan.py --group b,c,d,e --recipe paper
    python scripts/run_plan.py --group g --include-optional --recipe paper
    python scripts/run_plan.py --markdown                 # the README table
    python scripts/run_plan.py --group a --dry-run --execute   # check the commands, load nothing

Presets are in configs/plan/presets.yaml. GPU-hours are planning estimates. Optional
presets are skipped unless --include-optional (or named with --preset). ${NAME} in a
command is read from the environment; with --execute an unset one stops the run before
anything starts. --recipe paper adds `--recipe paper` to the training runs of groups b-e
and of the optional group g.
"""
import argparse
import os
import subprocess
import sys

from bsf_text.config import REPO_ROOT
from bsf_text.plan import (group_totals, load_plan, placeholders, select, substitute, table,
                           to_markdown)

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
p.add_argument("--markdown", action="store_true")
a = p.parse_args()

plan = load_plan(a.plan)
rows = table(plan, a.recipe)
groups = [g.strip() for g in a.group.split(",")] if a.group else None
rows = select(rows, groups, a.preset, a.include_optional or a.list)
if a.dry_run:
    rows = [dict(r, cmd=r["cmd"] + ["--dry-run"]) for r in rows if r["kind"] == "train"]

if a.markdown:
    print(to_markdown(rows))
    sys.exit(0)
if a.list:
    print(f"{'name':22s} {'grp':3s} {'kind':5s} {'layers':14s} {'tokens':>7s} {'atoms':>8s} {'GPU-h':>6s}")
    for r in rows:
        tok = "" if r["tokens"] is None else f"{r['tokens'] / 1e6:g}M"
        atoms = "" if r["atoms"] is None else f"{r['atoms']:,}"
        print(f"{r['name']:22s} {r['group']:3s} {r['kind']:5s} {r['layers']:14s} {tok:>7s} "
              f"{atoms:>8s} {r['gpu_h']:6.1f}" + ("  (optional)" if r["optional"] else ""))
else:
    for r in rows:
        print(f"# {r['name']}  [{r['group']}]  ~{r['gpu_h']:.1f} GPU-h"
              + ("  (optional)" if r["optional"] else ""))
        print(" ".join(r["cmd"]) + "\n")
for label, sel in (("GPU-h (estimate)", [r for r in rows if not r["optional"]]),
                   ("optional, in addition", [r for r in rows if r["optional"]])):
    tot = group_totals(sel)
    if tot:
        print(f"{label}: " + ", ".join(f"{g} {h:.1f}" for g, h in sorted(tot.items()))
              + f"; total {sum(tot.values()):.1f}")

if a.execute:
    try:                                      # every placeholder is checked before anything starts
        cmds = [substitute(r["cmd"], os.environ) for r in rows]
    except KeyError as e:
        sys.exit(f"not started: {e.args[0]} "
                 f"(needed: {sorted({n for r in rows for n in placeholders(r['cmd'])})})")
    for r, cmd in zip(rows, cmds):
        print(f"\n=== {r['name']} ===\n{' '.join(cmd)}", flush=True)
        subprocess.run([sys.executable] + cmd[1:], check=True, cwd=REPO_ROOT)
