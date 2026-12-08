"""GPU memory of a training run: an estimate from the run's shape, and the preflight rule.

All figures are in GiB (bytes / 2**30). nvidia-smi prints MiB; MiB / 1024 is this unit.

What a run holds on the GPU:

    gemma     the language model in bf16: 17.2 GiB of weights, computed from the
              architecture of Gemma-2-9B (GEMMA). --trim-gemma parks the decoder layers
              above the deepest trained layer on the CPU: 0.37 GiB each.
    overhead  what is neither a weight nor a tensor of the trainer: the CUDA context,
              the activations of the Gemma forward, memory the allocator holds but does
              not use. One fitted number, OVERHEAD_GIB.
    params    per trained layer: weights, gradients and the two Adam moments, 16 bytes
              per number. Untied variants hold an encoder and a decoder entry per (atom,
              dimension); the Grassmannian variant is tied, one matrix.
    step      the tensors of one training step, beyond `params`. Layers of one pass take
              their steps one after the other, so this is counted once, not per layer.
    auxk      what the aux term adds to `step` when every block is dead.

`step` and `auxk` are a TENSOR COUNT, not a GPU measurement. tests/test_memory_model.py
runs real training steps on the CPU under the PyTorch profiler and adds up the bytes of
every live tensor; the constants below reproduce that count (the test keeps them within
8 %). With c = 4 * batch * atoms bytes (a tensor of codes, [N, G, S]), g = c / S (a
tensor of block norms, [N, G]) and D = 4 * atoms * d bytes (a decoder-sized tensor), the
peak of a step above `params` is the largest of its phases:

    main       forward and backward of the reconstruction    2.04 c + 3.26 g + 0.10 D
    optimiser  Adam and the decoder normalisation            3.02 D
    AuxK, F = 1, every block dead                            4.00 c + 3.00 g + 1.25 D
    AuxK, F < 1, every block dead   (1.89 + 1.11 F) c + (2.02 + 1.00 F) g + 0.24 D
                                    and never less than      3.01 c + 0.96 g + 0.06 D

The Grassmannian variant adds c + D to every phase but the optimiser's (the scaled
codes and the QR output), and c + 2 D to the last line.

So `--auxk-batch-frac F` does not make the aux term free. F = 1 gathers the dead blocks'
codes and atoms; F < 1 uses a mask instead (auxk.py) and costs much less, but the last
line stays whatever F is: the gradient of the sub-batch codes is written into a tensor
of the whole batch. Whether that shows as extra memory depends on the block size: at
block size 1 the main phase is larger than the F < 1 aux phases up to about F = 0.6.

THE FITTED PART. Two readings were reported for one 48 GB-class card, one run each, as
nvidia-smi showed them on a card with 47.7: about 45.6 for 131,072 atoms at block size
1, batch 4096, one layer per pass, AuxK idle; about 40.2 for Grassmannian 43,690 x 3.
OVERHEAD_GIB makes the first come out. GRASS_GPU_D makes the second come out: the
batched QR needs more on a GPU than the CPU count shows. Everything else follows from
the count, which a GPU need not match (its kernels use their own work space). No other
shape has been measured. Measure with the group m presets
(scripts/run_plan.py --group m --execute): they log the real peaks.

Preflight rule for `bsf.train.min_free_gb: auto` (verdict):
    free < gemma + overhead + params      refuse: the run cannot fit
    free < base (before AuxK)             warn, and list the remedies
    free < worst case (every block dead)  warn, and list the remedies with their estimates
    less than MARGIN_GIB to spare         say that it is tight
A number instead of `auto` keeps the old rule: refuse below that number, nothing else.
With --train-device on another card, Gemma and the trainer are checked on their own cards.
"""
from __future__ import annotations

import math

GIB = 2 ** 30
OOM_EXIT_CODE = 12                    # scripts/09_train_bsf.py: the GPU ran out of memory

# Gemma-2-9B: 42 layers, hidden 3584, MLP 14336, 16 heads of 256 (8 key/value heads),
# vocabulary 256,000, tied embedding. Parameters, 2 bytes each in bf16.
_H, _MLP, _Q, _KV, _VOCAB = 3584, 14336, 16 * 256, 8 * 256, 256000
GEMMA = {"n_layers": 42,
         "layer_bytes": 2 * (_H * (2 * _Q + 2 * _KV) + 3 * _H * _MLP + 4 * _H),
         "other_bytes": 2 * (_VOCAB * _H + _H)}                  # embedding (= lm_head), final norm
GEMMA_WEIGHTS_GIB = (GEMMA["n_layers"] * GEMMA["layer_bytes"] + GEMMA["other_bytes"]) / GIB
GEMMA_LAYER_GIB = GEMMA["layer_bytes"] / GIB

BYTES_PER_FLOAT_TRAINED = 16          # value, gradient, Adam first and second moment
OVERHEAD_GIB = 3.6                    # fitted to one reading, see the module docstring
OVERHEAD_TRAIN_GIB = 0.5              # the share of it on the trainer's card (assumed: a CUDA context)
GRASS_GPU_D = 1.26                    # fitted to one reading: decoder-sized tensors for the QR on a GPU
MARGIN_GIB = 2.0                      # less to spare than this is called tight
TIED = ("grassmannian",)

# phase -> (c, g, D) coefficients, and what a tied (Grassmannian) dictionary adds
PHASES = {"main": ((2.04, 3.26, 0.10), (1.0, 0.0, 1.0)),
          "optimiser": ((0.0, 0.0, 3.02), (0.0, 0.0, 0.0)),
          "aux_full": ((4.00, 3.00, 1.25), (1.0, 0.0, 1.0)),
          "aux_sub": ((1.89, 2.02, 0.24), (1.0, 0.0, 1.0)),      # plus AUX_SUB_F * F
          "aux_floor": ((3.01, 0.96, 0.06), (1.0, 0.0, 2.0))}
AUX_SUB_F = (1.11, 1.00, 0.0)


def _phase(name: str, c: float, g: float, D: float, tied: bool, F: float = 0.0) -> float:
    k, t = PHASES[name]
    k = [a + (b if tied else 0.0) for a, b in zip(k, t)]
    if name == "aux_sub":
        k = [a + b * F for a, b in zip(k, AUX_SUB_F)]
    return k[0] * c + k[1] * g + k[2] * D


def step_bytes(variant: str, d: int, n_groups: int, group_size: int, batch_size: int,
               auxk: bool = False, auxk_select: str = "dead", auxk_batch_frac: float = 1.0) -> dict:
    """The tensor count of one training step, in bytes above the weights, gradients and
    Adam moments: {"base": no block dead, "worst": every block dead, "phases": {...}}.
    `worst` equals `base` without AuxK. runner_up always reconstructs with a mask over
    all blocks, the F < 1 path, whatever F is."""
    atoms, S = int(n_groups) * int(group_size), int(group_size)
    c = 4.0 * int(batch_size) * atoms
    g, D, tied = c / S, 4.0 * atoms * int(d), str(variant) in TIED
    F = float(auxk_batch_frac)
    ph = {"main": _phase("main", c, g, D, tied), "optimiser": _phase("optimiser", c, g, D, tied)}
    base = max(ph.values())
    if auxk:
        if F >= 1.0 and auxk_select == "dead":
            ph["aux_full"] = _phase("aux_full", c, g, D, tied)
        else:
            ph["aux_sub"] = _phase("aux_sub", c, g, D, tied, min(F, 1.0))
            if F < 1.0:
                ph["aux_floor"] = _phase("aux_floor", c, g, D, tied)
    return {"base": base, "worst": max(ph.values()), "phases": ph, "code": c, "decoder": D}


def gemma_weights_gib(trimmed_layers: int = 0, gemma_gib: float | None = None) -> float:
    """Gemma's weights on the GPU, after `trimmed_layers` decoder layers are parked."""
    full = GEMMA_WEIGHTS_GIB if gemma_gib is None else float(gemma_gib)
    return full - max(0, int(trimmed_layers)) * GEMMA_LAYER_GIB


def train_estimate(variant: str, d: int, n_groups: int, group_size: int, batch_size: int,
                   layers_per_pass: int = 1, auxk: bool = False, auxk_select: str = "dead",
                   auxk_batch_frac: float = 1.0, gemma_gib: float | None = None,
                   trimmed_layers: int = 0, separate_device: bool = False) -> dict:
    """Estimated GPU memory of one training group, in GiB. See the module docstring.

    layers_per_pass: the layers that are trained together (the largest group of the run).
    trimmed_layers: decoder layers of Gemma that --trim-gemma parks on the CPU.
    separate_device: the trainer has its own card (--train-device): the estimate then has
    two parts, `gemma_dev_gib` and the trainer's `certain/base/worst`.
    """
    atoms, lpp = int(n_groups) * int(group_size), max(1, int(layers_per_pass))
    tied = str(variant) in TIED
    params = lpp * atoms * int(d) * (1 if tied else 2) * BYTES_PER_FLOAT_TRAINED / GIB
    st = step_bytes(variant, d, n_groups, group_size, batch_size, auxk, auxk_select, auxk_batch_frac)
    qr = GRASS_GPU_D * st["decoder"] / GIB if tied else 0.0
    step, worst_step = st["base"] / GIB + qr, st["worst"] / GIB + qr
    gemma = gemma_weights_gib(trimmed_layers, gemma_gib)
    gemma_dev = gemma + OVERHEAD_GIB - (OVERHEAD_TRAIN_GIB if separate_device else 0.0)
    fixed = OVERHEAD_TRAIN_GIB if separate_device else gemma_dev       # on the trainer's card
    return {"gemma_gib": gemma, "overhead_gib": OVERHEAD_GIB, "params_gib": params,
            "step_gib": step, "auxk_worst_gib": worst_step - step,
            "layers_per_pass": lpp, "atoms": atoms, "batch_size": int(batch_size),
            "variant": str(variant), "group_size": int(group_size), "d": int(d),
            "auxk": bool(auxk), "auxk_select": str(auxk_select),
            "auxk_batch_frac": float(auxk_batch_frac), "trimmed_layers": int(trimmed_layers),
            "separate_device": bool(separate_device),
            "gemma_dev_gib": gemma_dev,
            "certain_gib": fixed + params, "base_gib": fixed + params + step,
            "worst_gib": fixed + params + worst_step}


def with_options(est: dict, **change) -> dict:
    """The estimate of the same run with some options changed: batch_size,
    auxk_batch_frac, trimmed_layers, separate_device."""
    kw = {k: est[k] for k in ("variant", "d", "batch_size", "layers_per_pass", "auxk",
                              "auxk_select", "auxk_batch_frac", "trimmed_layers", "separate_device")}
    kw.update(change)
    return train_estimate(n_groups=est["atoms"] // est["group_size"], group_size=est["group_size"],
                          gemma_gib=est["gemma_gib"] + est["trimmed_layers"] * GEMMA_LAYER_GIB, **kw)


def estimate_from_cfg(cfg, layers_per_pass: int | None = None, deepest_layer: int | None = None,
                      separate_device: bool | None = None) -> dict:
    """The estimate for the run that `cfg` describes (after the CLI overrides).

    layers_per_pass: the largest group that will actually be trained (a single layer is
    one layer, whatever the config says). deepest_layer: the deepest layer of that group,
    for --trim-gemma. The estimate keeps it as `deepest_layer`."""
    from .auxk import auxk_options
    b, t = cfg.bsf, cfg.bsf.train
    ax = auxk_options(b, t)
    lpp = int(getattr(t, "layers_per_pass", 1)) if layers_per_pass is None else int(layers_per_pass)
    n_layers = int(getattr(cfg.activations, "n_layers", GEMMA["n_layers"]))
    trim = bool(getattr(t, "trim_gemma", False)) and deepest_layer is not None
    if separate_device is None:
        separate_device = str(getattr(t, "device", "cuda:0")) not in ("cuda:0", "cuda", "cpu")
    est = train_estimate(b.variant, cfg.activations.d_model, b.n_groups, b.group_size,
                         t.batch_size, lpp, ax["enabled"], ax["select"], ax["batch_frac"],
                         getattr(t, "gemma_gib", None),
                         n_layers - 1 - int(deepest_layer) if trim else 0, separate_device)
    est["deepest_layer"] = deepest_layer
    est["n_layers"] = n_layers
    return est


def group_estimate(cfg, groups: list) -> dict:
    """The estimate of the group that needs most among `groups` (lists of layers trained
    together): the layers actually trained together, not layers_per_pass if fewer are
    left; and, with --trim-gemma, the deepest layer, above which least can be parked."""
    ests = [estimate_from_cfg(cfg, len(g), max(g)) for g in groups]
    # ties go to the deepest layer: it has the least to park under --trim-gemma
    est = dict(max(ests, key=lambda e: (e["worst_gib"], e["deepest_layer"])))
    est["groups"] = ests              # remedies() judges an option by its worst group
    return est


def describe(est: dict) -> str:
    """A few lines for the console."""
    lpp = est["layers_per_pass"]
    per = f" ({lpp} layers)" if lpp > 1 else ""
    trim = (f" ({est['trimmed_layers']} layers parked on the CPU)" if est["trimmed_layers"] else "")
    if est["separate_device"]:
        s = (f"GPU memory estimate: Gemma's card {est['gemma_dev_gib']:.1f} GiB{trim}; the "
             f"trainer's card: parameters and Adam{per} {est['params_gib']:.1f} + step tensors "
             f"{est['step_gib']:.1f} + {OVERHEAD_TRAIN_GIB:.1f} = {est['base_gib']:.1f} GiB")
    else:
        s = (f"GPU memory estimate: Gemma {est['gemma_gib']:.1f}{trim} + overhead "
             f"{est['overhead_gib']:.1f} + parameters and Adam{per} {est['params_gib']:.1f} + "
             f"step tensors {est['step_gib']:.1f} = {est['base_gib']:.1f} GiB")
    if est["auxk"]:
        when = ("always in use" if est["auxk_select"] == "runner_up"
                else "worst case: every block dead; 0 while nothing is dead")
        s += (f"\n  AuxK adds up to {est['auxk_worst_gib']:.1f} GiB ({when}; "
              f"batch_frac {est['auxk_batch_frac']:g}): {est['worst_gib']:.1f} GiB")
    return s + ("\n  (an estimate: a tensor count plus two fitted numbers, not a measurement; "
                "GiB as nvidia-smi shows MiB / 1024)")


def fitting_batch_frac(est: dict, free_gib: float, margin: float = 0.0) -> float | None:
    """The largest --auxk-batch-frac (2 decimals, below 1) whose worst case fits in
    `free_gib` by this estimate; None if none does (the floor of the aux term does not
    depend on F, so a small F is no guarantee) or if the run has no AuxK."""
    if not est["auxk"]:
        return None
    for f in range(99, 0, -1):
        if with_options(est, auxk_batch_frac=f / 100.0)["worst_gib"] + margin <= float(free_gib):
            return f / 100.0
    return None


def remedies(est: dict, free_gib: float) -> list:
    """What can be done when the run does not fit on its card, in the order to try them:
    [(option, what it changes, estimate dict)]. Each estimate is of the run with that one
    option added to the options it already has. A run with several groups of layers
    (est["groups"], from group_estimate) is judged by the group that needs most WITH the
    option: under --trim-gemma that is the deepest group, which has least to park."""
    out = []
    groups = est.get("groups") or [est]
    worst = lambda es: max(es, key=lambda e: e["worst_gib"])
    if not est["separate_device"]:
        e = worst([with_options(g, separate_device=True) for g in groups])
        out.append(("--train-device cuda:1", "a second card for the dictionaries, if one is "
                    "free; no number changes", e))
    n_layers = int(est.get("n_layers", GEMMA["n_layers"]))
    above = [n_layers - 1 - int(g["deepest_layer"]) for g in groups
             if g.get("deepest_layer") is not None]
    # no help on the trainer's own card: Gemma is not there
    if not est["trimmed_layers"] and not est["separate_device"] and len(above) == len(groups) \
            and min(above) > 0:
        e = worst([with_options(g, trimmed_layers=n) for g, n in zip(groups, above)])
        n, top = min(above), n_layers - 1 - min(above)
        out.append(("--trim-gemma", f"parks the layers of Gemma above the trained one on the "
                    f"CPU (at least {n}, above layer {top}: {n * GEMMA_LAYER_GIB:.1f} GiB); "
                    "no number changes", e))
    if est["auxk"]:
        # the largest F that leaves the margin; if none does, F is no way out on its own:
        # the floor of the aux term does not depend on F. 0.25 is then shown as it is.
        f = fitting_batch_frac(est, free_gib, MARGIN_GIB)
        cur = est["auxk_batch_frac"]
        if f is None and cur > 0.25:
            f = 0.25
        if f is not None and f < cur:
            out.append((f"--auxk-batch-frac {f:g}", "the aux term on a part of each batch: the "
                        "same loss in expectation, a noisier AuxK gradient. Its memory has a "
                        "floor that does not depend on F", with_options(est, auxk_batch_frac=f)))
    half = est["batch_size"] // 2
    if half >= 1:
        out.append((f"--batch-size {half}", "a recipe change: twice the steps for the same "
                    "tokens; use it for every run that is compared", with_options(est, batch_size=half)))
    return out


def _remedy_text(est: dict, free_gib: float) -> str:
    lines = []
    for i, (opt, what, e) in enumerate(remedies(est, free_gib), 1):
        fits = ("fits" if e["worst_gib"] + MARGIN_GIB <= free_gib else
                f"tight, less than {MARGIN_GIB:g} GiB to spare" if e["worst_gib"] <= free_gib
                else "does not fit alone")
        lines.append(f"    {i}. {opt}: {what}. Estimate {e['base_gib']:.1f} GiB, worst case "
                     f"{e['worst_gib']:.1f} GiB: {fits}.")
    return ("\n  Remedies, in this order (they can be combined):\n" + "\n".join(lines)
            + "\n  Then measure: scripts/run_plan.py --group m --execute with the same options.")


def oom_message(est: dict, card_gib: float | None = None) -> str:
    """What to print when a run ran out of GPU memory: the estimate and the remedies."""
    room = est["worst_gib"] if card_gib is None else float(card_gib)
    card = "" if card_gib is None else f" The card has {card_gib:.1f} GiB."
    return (f"The estimate for this run was {est['base_gib']:.1f} GiB before AuxK and "
            f"{est['worst_gib']:.1f} GiB with every block dead.{card}"
            + _remedy_text(est, room))


def verdict(est: dict, free_gib: float) -> tuple:
    """("refuse" | "warn_base" | "warn_auxk" | "tight" | "ok", message) under the auto
    rule, for the card that holds the trainer (and Gemma, unless separate_device)."""
    free = float(free_gib)
    what = "the parameters" if est["separate_device"] else "Gemma and the parameters"
    if free < est["certain_gib"]:
        return "refuse", (f"only {free:.1f} GiB free; {what} alone need "
                          f"{est['certain_gib']:.1f} GiB. The run cannot fit."
                          + _remedy_text(est, free))
    if free < est["base_gib"]:
        return "warn_base", (f"{free:.1f} GiB free, the estimate is {est['base_gib']:.1f} GiB "
                             "before AuxK. It may not fit." + _remedy_text(est, free))
    if est["auxk"] and free < est["worst_gib"]:
        return "warn_auxk", (
            f"{free:.1f} GiB free covers the estimate before AuxK ({est['base_gib']:.1f} GiB) but "
            f"not its worst case ({est['worst_gib']:.1f} GiB, every block dead). AuxK starts "
            "after the dead window, so an out-of-memory error would come hours into the run."
            + _remedy_text(est, free))
    if free < est["worst_gib"] + MARGIN_GIB:
        return "tight", (f"{free:.1f} GiB free, the estimate is {est['worst_gib']:.1f} GiB: less "
                         f"than {MARGIN_GIB:g} GiB to spare, and the estimate is rough. Measure "
                         "first: scripts/run_plan.py --group m --execute.")
    return "ok", f"{free:.1f} GiB free covers the estimate ({est['worst_gib']:.1f} GiB)."
