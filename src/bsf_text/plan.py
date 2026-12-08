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
RECIPE_GROUPS = ("b", "c", "d", "e", "g", "m")  # groups that `--recipe` on the command line reaches
# ${NAME} must be set in the environment; ${NAME:-default} falls back to `default`
_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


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


def script_accepts(script: str, flag: str) -> bool:
    """Does scripts/<script> define the command-line flag? Read from its source (script
    09 defines its flags in train_cli.py), so a forwarded flag never reaches a script
    that would reject it."""
    src = (REPO_ROOT / script).read_text()
    if script == TRAIN_SCRIPT:
        src += (Path(__file__).parent / "train_cli.py").read_text()
    return f'"{flag}"' in src


def gpu_hours(p: dict, cost: dict) -> float:
    """Planning estimate, linear in atoms, tokens and layers (see presets.yaml). A preset
    with its own `gpu_h` (the memory checks: 60 steps) keeps that figure."""
    if p.get("gpu_h") is not None:
        return float(p["gpu_h"])
    h = (float(cost["gpu_h_per_layer"])
         * int(p["n_groups"]) * int(p["group_size"]) / float(cost["ref_atoms"])
         * float(p["tokens"]) / float(cost["ref_tokens"]) * n_layers(p))
    if p.get("auxk"):
        h *= float(cost["auxk_factor"])
    if p["variant"] == "grassmannian":
        h *= float(cost["grassmannian_factor"])
    return h


def table(plan: dict, recipe: str | None = None, layers: str | None = None,
          auxk_batch_frac: float | None = None, config: str | None = None,
          min_free_gb=None, max_loaded: int | None = None, train_device: str | None = None,
          trim_gemma: bool = False, batch_size: int | None = None) -> list:
    """One row per preset and per evaluation: name, group, kind, optional, check, gpu_h, cmd, ...

    Options of scripts/run_plan.py, applied here so that printing and running agree:
      recipe           `--recipe` for the training presets of RECIPE_GROUPS
      layers           replaces the layers of the TRAINING presets (not the memory checks);
                       the run name stays, so the run can be extended to the other layers later
      auxk_batch_frac  `--auxk-batch-frac` for EVERY AuxK training preset, checks included:
                       the arms that are compared must not differ in it
      batch_size       `--batch-size` for every training preset, checks included, that does
                       not set one itself (it changes the recipe: same rule as above)
      train_device     `--train-device` for every training preset (changes no number)
      trim_gemma       `--trim-gemma` for every training preset (changes no number)
      min_free_gb      `--min-free-gb` for every training preset
      config           `--config` for every script that has the flag
      max_loaded       `--max-loaded` for the evaluation scripts that have the flag
    """
    rows = []
    for name, p in plan["presets"].items():
        check = bool(p.get("check", False))
        if layers is not None and not check:
            p = {k: v for k, v in p.items() if k != "n_layers"}
            p["layers"] = str(layers)
        # --recipe on the command line applies to groups b-e, the optional group g and the
        # memory checks m; group a compares recipes itself
        rec = recipe if p["group"] in RECIPE_GROUPS else None
        G, S = int(p["n_groups"]), int(p["group_size"])
        cmd = train_command(name, p, rec)
        if auxk_batch_frac is not None and p.get("auxk"):
            cmd += ["--auxk-batch-frac", f"{float(auxk_batch_frac):g}"]
        if batch_size is not None and "--batch-size" not in cmd:
            cmd += ["--batch-size", str(int(batch_size))]
        if train_device is not None:
            cmd += ["--train-device", str(train_device)]
        if trim_gemma:
            cmd.append("--trim-gemma")
        if min_free_gb is not None:
            cmd += ["--min-free-gb", str(min_free_gb)]
        if config is not None:
            cmd += ["--config", str(config)]
        rows.append({"name": name, "group": p["group"], "kind": "train", "check": check,
                     "optional": bool(p.get("optional", False)), "layers": str(p["layers"]),
                     "tokens": float(p["tokens"]), "atoms": G * S,
                     "shape": f"{G:,} x {S}, l0 {int(p['l0'])}",
                     "gpu_h": gpu_hours(p, plan["cost"]), "cmd": cmd})
    for e in plan.get("evals", []):
        cmd = shlex.split(e["cmd"])
        if config is not None and script_accepts(cmd[1], "--config"):
            cmd += ["--config", str(config)]
        if max_loaded is not None and script_accepts(cmd[1], "--max-loaded"):
            cmd += ["--max-loaded", str(int(max_loaded))]
        rows.append({"name": e["name"], "group": e.get("group", "f"), "kind": "eval", "check": False,
                     "optional": bool(e.get("optional", False)), "layers": "", "tokens": None,
                     "atoms": None, "shape": "", "gpu_h": float(e.get("gpu_h", 0.0)), "cmd": cmd})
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


def split_totals(rows: list) -> list:
    """[(label, {group: GPU-h})]: the plan, the optional runs, the memory checks. The
    checks are short test runs and are not part of the plan's total."""
    parts = (("GPU-h (estimate)", [r for r in rows if not r["optional"] and not r.get("check")]),
             ("optional, in addition", [r for r in rows if r["optional"] and not r.get("check")]),
             ("memory checks, not counted", [r for r in rows if r.get("check")]))
    return [(label, group_totals(sel)) for label, sel in parts if sel]


def placeholders(cmd: list) -> list:
    """Names that MUST come from the environment (those without a default)."""
    return sorted({n for part in cmd for n, d in _PLACEHOLDER.findall(part)
                   if f"${{{n}}}" in part})


def placeholder_defaults(cmd: list) -> dict:
    """{name: default} of the ${NAME:-default} placeholders."""
    out = {}
    for part in cmd:
        for m in _PLACEHOLDER.finditer(part):
            if m.group(2) is not None:
                out[m.group(1)] = m.group(2)
    return out


def substitute(cmd: list, env: dict) -> list:
    """Fill ${NAME} and ${NAME:-default} from `env`. An unset or empty ${NAME} is an
    error; an unset or empty ${NAME:-default} becomes `default`."""
    missing = [n for n in placeholders(cmd) if not env.get(n)]
    if missing:
        raise KeyError(f"environment variable(s) not set: {', '.join(missing)}")
    fill = lambda m: env.get(m.group(1)) or m.group(2)
    return [_PLACEHOLDER.sub(fill, part) for part in cmd]


def to_markdown(rows: list) -> str:
    out = ["| name | group | layers | tokens | atoms (G x S, l0) | GPU-h (estimate) | command |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        tok = "" if r["tokens"] is None else f"{r['tokens'] / 1e6:g}M"
        atoms = "" if r["atoms"] is None else f"{r['atoms']:,} ({r['shape']})"
        name = r["name"] + (" (optional)" if r["optional"] else "") + (" (check)" if r.get("check") else "")
        out.append(f"| {name} | {r['group']} | {r['layers']} | {tok} | {atoms} | "
                   f"{r['gpu_h']:.1f} | `{' '.join(r['cmd'])}` |")
    out.append("")
    labels = {"GPU-h (estimate)": "Totals (GPU-h, estimate)",
              "optional, in addition": "Optional runs, in addition",
              "memory checks, not counted": "Memory checks (60 steps each), not counted"}
    for label, tot in split_totals(rows):
        out.append(f"{labels[label]}: " + ", ".join(f"{g} {h:.1f}" for g, h in sorted(tot.items()))
                   + f"; all {sum(tot.values()):.1f}.")
    return "\n".join(out)


# ------------------------------------------------------------------ memory estimates
# The option sets of the README table "GPU memory": (label, flags added to the preset)
MEMORY_COLUMNS = (
    ("as planned", []),
    ("`--auxk-batch-frac 0.25`", ["--auxk-batch-frac", "0.25"]),
    ("`--trim-gemma`", ["--trim-gemma"]),
    ("`--trim-gemma --auxk-batch-frac 0.25`", ["--trim-gemma", "--auxk-batch-frac", "0.25"]),
    ("`--batch-size 2048 --auxk-batch-frac 0.25`", ["--batch-size", "2048", "--auxk-batch-frac", "0.25"]),
    ("`--batch-size 2048 --auxk-batch-frac 0.25 --trim-gemma`",
     ["--batch-size", "2048", "--auxk-batch-frac", "0.25", "--trim-gemma"]),
    ("`--train-device cuda:1` (the trainer's card)", ["--train-device", "cuda:1"]),
)
FULL_SIZE_ATOMS = 100_000          # the presets the table lists: the full-size dictionaries
CARD_GIB = 47.7                    # the card the two reported readings come from
EMPTY_CARD_USED_GIB = 0.4          # assumed: what such a card shows as used when idle. The
                                   # preflight compares with FREE memory, so the table does too


def preset_estimate(cmd: list, extra=()) -> dict:
    """The GPU memory estimate of a training command of the plan, as script 09 makes it:
    the command line is parsed and applied to the default config. `extra`: more flags."""
    from .bsf_train import resolve_layers
    from .config import load_config
    from .memory import group_estimate
    from .train_cli import apply_overrides, build_parser, layer_groups
    a = build_parser().parse_args([x for x in cmd[2:] if x != "--overwrite"] + list(extra))
    cfg = load_config(a.config)
    apply_overrides(cfg, a)
    layers = resolve_layers(a.layers or cfg.bsf.train.layers, cfg.activations.n_layers)
    est = group_estimate(cfg, layer_groups(layers, layers, cfg.bsf.train.layers_per_pass))
    est["deepest_trained"] = max(layers)
    return est


def fit_word(est: dict, card_gib: float) -> str:
    from .memory import MARGIN_GIB
    free = card_gib - EMPTY_CARD_USED_GIB
    if est["worst_gib"] + MARGIN_GIB <= free:
        return "fits"
    return "tight" if est["worst_gib"] <= free else "no"


def memory_markdown(plan: dict, card_gib: float = CARD_GIB) -> str:
    """The README table: for every full-size training preset of the plan (not the
    optional ones, not the checks) and every option set of MEMORY_COLUMNS, the estimate
    before AuxK / with every block dead, in GiB, and whether it fits on `card_gib`."""
    from .memory import GEMMA_LAYER_GIB, MARGIN_GIB
    rows = [r for r in table(plan) if r["kind"] == "train" and not r["check"] and not r["optional"]
            and r["atoms"] >= FULL_SIZE_ATOMS]
    out = ["| preset (deepest layer) | " + " | ".join(c for c, _ in MEMORY_COLUMNS) + " |",
           "|---|" + "---|" * len(MEMORY_COLUMNS)]
    gemma_card = None
    for r in rows:
        cells = []
        for _, extra in MEMORY_COLUMNS:
            e = preset_estimate(r["cmd"], extra)
            cells.append(f"{e['base_gib']:.1f} / {e['worst_gib']:.1f} {fit_word(e, card_gib)}")
            if e["separate_device"]:
                gemma_card = e["gemma_dev_gib"]
        out.append(f"| {r['name']} ({preset_estimate(r['cmd'])['deepest_trained']}) | "
                   + " | ".join(cells) + " |")
    out += ["",
            f"Each cell: estimate before AuxK / with every block dead, in GiB, and whether the "
            f"second figure fits on a card with {card_gib:g} GiB, of which "
            f"{card_gib - EMPTY_CARD_USED_GIB:g} are taken as free when it is idle (the "
            f"preflight compares with the free memory): `fits` (at least {MARGIN_GIB:g} "
            f"GiB to spare), `tight`, `no`. In the last column Gemma has its own card and "
            f"needs about {gemma_card:.1f} GiB there. `--trim-gemma` frees "
            f"{GEMMA_LAYER_GIB:.2f} GiB per layer above the deepest trained one: "
            + ", ".join(f"{(41 - l) * GEMMA_LAYER_GIB:.1f} at layer {l}" for l in (35, 30, 23)) + "."]
    return "\n".join(out)


# ------------------------------------------------------------------ memory checks
MEMORY_OPTIONS = ("--auxk-batch-frac", "--batch-size", "--train-device", "--trim-gemma", "--recipe")


def check_status(returncode) -> str:
    from .memory import OOM_EXIT_CODE
    if returncode is None:
        return "not run"
    if returncode == OOM_EXIT_CODE:
        return "OUT OF MEMORY"
    return "OK" if returncode == 0 else f"FAILED (exit {returncode})"


def check_options(cmd: list) -> str:
    """The options of a check command that change its memory, as typed; '-' if none."""
    out, i = [], 0
    while i < len(cmd):
        if cmd[i] in MEMORY_OPTIONS:
            flag = cmd[i] == "--trim-gemma"
            out.append(cmd[i] if flag else f"{cmd[i]} {cmd[i + 1]}")
            i += 1 if flag else 2
        else:
            i += 1
    return " ".join(out) or "-"


def memory_summary(names: list, bsf_dir, status: dict | None = None, options: dict | None = None,
                   since: dict | None = None) -> list:
    """What the memory-check runs measured, one row per check and layer, from its train log.

    A check takes its first steps normally and counts every block as dead from
    all_dead_from_step on (records carry "phase"). The row has the peaks of both halves:
        base_alloc_gib, base_reserved_gib   last record before every block is dead
        alloc_gib, reserved_gib             last record (every block dead)
        s_per_step_base, s_per_step_dead    seconds per step of each half
        gemma_reserved_gib                  Gemma's card, if the trainer has its own
    status: {name: exit code}; options: {name: text}; since: {name: unix time}, a log older
    than that is from an earlier attempt and is ignored. A run without a usable log gives
    a row with step None."""
    import json
    rows = []
    for name in names:
        st = check_status((status or {}).get(name, 0))
        head = {"name": name, "status": st, "options": (options or {}).get(name, "-")}
        logs = [l for l in sorted(Path(bsf_dir, name).glob("layer_*/train_log.jsonl"))
                if l.stat().st_mtime >= (since or {}).get(name, 0.0)]
        if not logs:
            rows.append({**head, "layer": None, "step": None})
            continue
        for log in logs:
            recs = [json.loads(x) for x in log.read_text().splitlines() if x.strip()]
            last = recs[-1] if recs else {}
            base = [r for r in recs if r.get("phase") == "base"]
            base = base[-1] if base else {}
            dead = last if last.get("phase", "all_dead") == "all_dead" else {}
            row = {**head, "layer": int(log.parent.name.split("_")[1]), "step": last.get("step"),
                   "base_alloc_gib": base.get("gpu_alloc_gib"),
                   "base_reserved_gib": base.get("gpu_reserved_gib"),
                   "alloc_gib": dead.get("gpu_alloc_gib"), "reserved_gib": dead.get("gpu_reserved_gib"),
                   "gemma_reserved_gib": last.get("gemma_gpu_reserved_gib"),
                   "s_per_step_base": base.get("s_per_step"), "s_per_step_dead": None,
                   "n_dead": dead.get("n_dead"), "n_aux": dead.get("n_aux")}
            s0, s1 = base.get("s_per_step"), dead.get("s_per_step")
            if s0 is not None and s1 is not None and dead["step"] > base["step"]:
                # s_per_step is the mean since the loop started (a check starts at step 0):
                # take the first half out of it
                n0, n1 = base["step"], dead["step"]
                row["s_per_step_dead"] = (n1 * s1 - n0 * s0) / (n1 - n0)
            elif not base:
                row["s_per_step_dead"] = s1
            rows.append(row)
    return rows


def memory_table(rows: list) -> str:
    num = lambda v, f: "-" if v is None else format(v, f)
    pair = lambda a, r: f"{num(a, '.1f')} / {num(r, '.1f')}"
    w = max([len(r["name"]) for r in rows] + [5])
    wo = max([len(r.get("options", "-")) for r in rows] + [7])
    split = any(r.get("gemma_reserved_gib") is not None for r in rows)
    out = [f"{'check':{w}s} {'options':{wo}s} {'layer':>5s} {'steps':>5s} {'before AuxK':>13s} "
           f"{'every block dead':>17s} " + (f"{'Gemma card':>10s} " if split else "")
           + f"{'s/step':>6s} {'s/step dead':>11s} {'dead':>7s} {'aux':>5s}  status",
           f"{'':{w}s} {'':{wo}s} {'':5s} {'':5s} {'alloc / resv':>13s} {'alloc / resv':>17s} "
           + (f"{'resv':>10s} " if split else "") + f"{'':6s} {'':11s} {'blocks':>7s} {'blk':>5s}"]
    for r in rows:
        if r["step"] is None:
            out.append(f"{r['name']:{w}s} {r.get('options', '-'):{wo}s} no train log from this run"
                       f"  {r.get('status', '')}")
            continue
        out.append(f"{r['name']:{w}s} {r.get('options', '-'):{wo}s} {r['layer']:5d} {r['step']:5d} "
                   f"{pair(r['base_alloc_gib'], r['base_reserved_gib']):>13s} "
                   f"{pair(r['alloc_gib'], r['reserved_gib']):>17s} "
                   + (f"{num(r['gemma_reserved_gib'], '.1f'):>10s} " if split else "")
                   + f"{num(r['s_per_step_base'], '.2f'):>6s} {num(r['s_per_step_dead'], '.2f'):>11s} "
                   f"{num(r['n_dead'], 'd'):>7s} {num(r['n_aux'], 'd'):>5s}  {r.get('status', '')}")
    return "\n".join(out)


def cleanup_command(names: list) -> str:
    """The shell command that removes the artifacts and manifests of the given runs."""
    return ("rm -rf " + " ".join(f"artifacts/bsf/{n}" for n in names) + " && rm -f "
            + " ".join(f"results/manifests/{n}.json" for n in names))
