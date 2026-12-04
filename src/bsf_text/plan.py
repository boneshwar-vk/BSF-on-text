"""The run plan: named training presets, evaluation commands and a GPU-hour model.

Data lives in configs/plan/presets.yaml. Nothing here runs anything; scripts/run_plan.py
prints the commands or, with --execute, runs them.
"""
from __future__ import annotations
import re
import shlex
from pathlib import Path

import yaml

from .config import REPO_ROOT

PLAN_PATH = REPO_ROOT / "configs" / "plan" / "presets.yaml"
TRAIN_SCRIPT = "scripts/09_train_bsf.py"
RECIPE_GROUPS = ("b", "c", "d", "e", "g")       # groups that `--recipe` on the command line reaches
_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def load_plan(path=None) -> dict:
    with open(path or PLAN_PATH) as f:
        plan = yaml.safe_load(f)
    for name, p in plan["presets"].items():
        for k in ("group", "layers", "tokens", "variant", "n_groups", "group_size", "l0", "seed"):
            if k not in p:
                raise ValueError(f"preset {name!r} has no {k!r}")
    return plan


def _sci(x) -> str:
    """5e7, not 5e+07."""
    return f"{float(x):g}".replace("e+0", "e").replace("e+", "e")


def n_layers(p: dict) -> int:
    if "n_layers" in p:
        return int(p["n_layers"])
    from .bsf_train import resolve_layers
    return len(resolve_layers(str(p["layers"])))


def train_command(name: str, p: dict, recipe: str | None = None) -> list:
    """argv for one preset. Always its own run name and manifest."""
    cmd = ["python", TRAIN_SCRIPT, "--run-name", name,
           "--manifest", f"results/manifests/{name}.json", "--eval-every", "500",
           "--layers", str(p["layers"]), "--tokens", _sci(p["tokens"]),
           "--variant", str(p["variant"]), "--n-groups", str(int(p["n_groups"])),
           "--group-size", str(int(p["group_size"])), "--l0", str(int(p["l0"])),
           "--seed", str(int(p["seed"]))]
    if p.get("auxk"):
        cmd.append("--auxk")
        if p.get("auxk_alpha") is not None:
            cmd += ["--auxk-alpha", f"{float(p['auxk_alpha']):g}"]
    rec = p.get("recipe") or recipe
    if rec and rec != "default":
        cmd += ["--recipe", str(rec)]
    return cmd + [str(x) for x in p.get("extra", [])]


def gpu_hours(p: dict, cost: dict) -> float:
    """Planning estimate, linear in atoms, tokens and layers (see presets.yaml)."""
    h = (float(cost["gpu_h_per_layer"])
         * int(p["n_groups"]) * int(p["group_size"]) / float(cost["ref_atoms"])
         * float(p["tokens"]) / float(cost["ref_tokens"]) * n_layers(p))
    if p.get("auxk"):
        h *= float(cost["auxk_factor"])
    if p["variant"] == "grassmannian":
        h *= float(cost["grassmannian_factor"])
    return h


def table(plan: dict, recipe: str | None = None) -> list:
    """One row per preset and per evaluation: name, group, kind, optional, gpu_h, cmd, ..."""
    rows = []
    for name, p in plan["presets"].items():
        # --recipe on the command line applies to groups b-e and the optional group g;
        # group a compares recipes itself
        rec = recipe if p["group"] in RECIPE_GROUPS else None
        G, S = int(p["n_groups"]), int(p["group_size"])
        rows.append({"name": name, "group": p["group"], "kind": "train",
                     "optional": bool(p.get("optional", False)), "layers": str(p["layers"]),
                     "tokens": float(p["tokens"]), "atoms": G * S,
                     "shape": f"{G:,} x {S}, l0 {int(p['l0'])}",
                     "gpu_h": gpu_hours(p, plan["cost"]), "cmd": train_command(name, p, rec)})
    for e in plan.get("evals", []):
        rows.append({"name": e["name"], "group": e.get("group", "f"), "kind": "eval",
                     "optional": bool(e.get("optional", False)), "layers": "", "tokens": None,
                     "atoms": None, "shape": "", "gpu_h": float(e.get("gpu_h", 0.0)),
                     "cmd": shlex.split(e["cmd"])})
    return rows


def select(rows: list, groups=None, presets=None, include_optional: bool = False) -> list:
    if presets:
        known = {r["name"] for r in rows}
        missing = [n for n in presets if n not in known]
        if missing:
            raise KeyError(f"unknown preset(s) {missing}; known: {sorted(known)}")
        return [r for r in rows if r["name"] in presets]
    out = [r for r in rows if include_optional or not r["optional"]]
    if groups:
        out = [r for r in out if r["group"] in groups]
    return out


def group_totals(rows: list) -> dict:
    tot: dict = {}
    for r in rows:
        tot[r["group"]] = tot.get(r["group"], 0.0) + r["gpu_h"]
    return tot


def placeholders(cmd: list) -> list:
    return sorted({m for part in cmd for m in _PLACEHOLDER.findall(part)})


def substitute(cmd: list, env: dict) -> list:
    """Fill ${NAME} from `env`. An unset or empty name is an error."""
    missing = [n for n in placeholders(cmd) if not env.get(n)]
    if missing:
        raise KeyError(f"environment variable(s) not set: {', '.join(missing)}")
    return [_PLACEHOLDER.sub(lambda m: env[m.group(1)], part) for part in cmd]


def to_markdown(rows: list) -> str:
    out = ["| name | group | layers | tokens | atoms (G x S, l0) | GPU-h (estimate) | command |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        tok = "" if r["tokens"] is None else f"{r['tokens'] / 1e6:g}M"
        atoms = "" if r["atoms"] is None else f"{r['atoms']:,} ({r['shape']})"
        name = r["name"] + (" (optional)" if r["optional"] else "")
        out.append(f"| {name} | {r['group']} | {r['layers']} | {tok} | {atoms} | "
                   f"{r['gpu_h']:.1f} | `{' '.join(r['cmd'])}` |")
    out.append("")
    for label, sel in (("Totals (GPU-h, estimate)", [r for r in rows if not r["optional"]]),
                       ("Optional runs, in addition", [r for r in rows if r["optional"]])):
        tot = group_totals(sel)
        if tot:
            out.append(f"{label}: " + ", ".join(f"{g} {h:.1f}" for g, h in sorted(tot.items()))
                       + f"; all {sum(tot.values()):.1f}.")
    return "\n".join(out)
