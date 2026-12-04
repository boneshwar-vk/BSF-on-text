"""Training curves from the trainer's train_log.jsonl files.

matplotlib is imported inside the plotting function (Agg backend), so importing this
module needs no display and no matplotlib.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path

CURVE_COLS = ("run", "layer", "step", "tokens", "recon", "heldout_nmse", "dead_frac", "aux",
              "lr", "elapsed_s")


def read_train_log(path) -> list:
    """Records of one train_log.jsonl, sorted by step. A resumed or restarted run
    appends to the file, so a step can appear twice: the last record wins."""
    by_step = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:              # a line cut off by a crash
            continue
        by_step[int(rec["step"])] = rec
    return [by_step[s] for s in sorted(by_step)]


def curve_table(runs: dict, layers=None) -> list:
    """runs: {name: run directory (holding layer_XX/train_log.jsonl)} -> flat rows (CURVE_COLS)."""
    rows = []
    for name, run_dir in runs.items():
        for d in sorted(Path(run_dir).glob("layer_*")):
            log = d / "train_log.jsonl"
            if not log.exists():
                continue
            layer = int(d.name.split("_")[1])
            if layers is not None and layer not in layers:
                continue
            for r in read_train_log(log):
                ho = r.get("heldout") or {}
                rows.append({"run": name, "layer": layer, "step": r["step"],
                             "tokens": r.get("tokens"), "recon": r.get("recon"),
                             "heldout_nmse": ho.get("nmse"), "dead_frac": r.get("dead_frac"),
                             "aux": r.get("aux"), "lr": r.get("lr"),
                             "elapsed_s": r.get("elapsed_s")})
    return rows


def write_csv(rows: list, path, cols=CURVE_COLS) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cols), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _rolling(y, k):
    import numpy as np
    y = np.asarray(y, float)
    if k <= 1 or len(y) < 2:
        return y
    k = min(int(k), len(y))
    c = np.cumsum(np.insert(y, 0, 0.0))
    out = np.empty_like(y)
    for i in range(len(y)):                       # trailing mean over at most k points
        j = max(0, i + 1 - k)
        out[i] = (c[i + 1] - c[j]) / (i + 1 - j)
    return out


def plot_training(runs: dict, layers, out, smooth: int = 20) -> list:
    """One column per layer. Row 1: train recon (line, rolling mean over `smooth` log
    points) and held-out nMSE (markers) against tokens. Row 2: dead fraction of the
    training window against tokens. One colour per run. Also writes <out stem>.csv.
    Returns the table rows."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layers = list(layers)
    rows = curve_table(runs, layers)
    out = Path(out)
    write_csv(rows, out.with_suffix(".csv"))
    fig, axes = plt.subplots(2, len(layers), figsize=(4.6 * len(layers), 6.4), squeeze=False,
                             sharex="col")
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for j, layer in enumerate(layers):
        for i, name in enumerate(runs):
            c = colors[i % len(colors)]
            rr = [r for r in rows if r["run"] == name and r["layer"] == layer]
            if not rr:
                continue
            tok = [r["tokens"] for r in rr]
            rec = [(t, r["recon"]) for t, r in zip(tok, rr) if r["recon"] is not None]
            if rec:
                axes[0][j].plot([t for t, _ in rec], _rolling([v for _, v in rec], smooth),
                                color=c, lw=1.4, label=name)
            ho = [(r["tokens"], r["heldout_nmse"]) for r in rr if r["heldout_nmse"] is not None]
            if ho:
                axes[0][j].plot(*zip(*ho), ls="", marker="o", ms=3.5, color=c)
            dead = [(r["tokens"], r["dead_frac"]) for r in rr if r["dead_frac"] is not None]
            if dead:
                axes[1][j].plot(*zip(*dead), color=c, lw=1.4, label=name)
        axes[0][j].set_title(f"layer {layer}")
        axes[0][j].set_yscale("log")
        axes[1][j].set_xlabel("training tokens")
        axes[1][j].set_ylim(-0.02, 1.02)
    axes[0][0].set_ylabel("train recon (line), held-out nMSE (markers)")
    axes[1][0].set_ylabel("dead fraction (training window)")
    # one legend entry per run, taken from every panel: a run can be missing from the
    # first layer (trained on other layers only)
    seen = {}
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    if seen:
        axes[0][0].legend([seen[n] for n in runs if n in seen], [n for n in runs if n in seen],
                          frameon=False, fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return rows
