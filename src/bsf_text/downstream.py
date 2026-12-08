"""The downstream computation on the KLE corpus, as functions: inputs, energies of one
featurizer, and the metrics of one layer set. scripts/13_downstream_kle.py writes the
comparison of several featurizers with these; scripts/18_repro_check.py uses the same
functions to find which cached position and which labels reproduce the earlier analysis.

Inputs (the ORIGINAL run's artifacts, read-only):
    <kle_out>/records.json, <kle_out>/resid_<variant>.npy  ([N, n_layers, d] float16)
    <kle_run>/uncertainty_measures.pkl (or files/ below it). A pickle: your own files only.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import numpy as np

from . import kle_io
from .energy import compute_energies
from .featurizers import featurizer_identity, load_featurizer, spec_layers
from .stats import downstream_metrics

CENTROIDS = ("loo", "full")


def resid_variants(kle_out) -> list:
    """The cached positions present in <kle_out>: the <variant> of every resid_<variant>.npy."""
    return sorted(p.name[len("resid_"):-len(".npy")] for p in Path(kle_out).glob("resid_*.npy"))


def load_kle(kle_run, measure: str) -> np.ndarray:
    """The configured KLE measure, one value per question. Unpickles the run's file."""
    files = kle_io.find_run_files(kle_run)
    if "uncertainty" not in files:
        raise SystemExit(f"uncertainty_measures.pkl not found under {Path(kle_run).name} or its files/")
    tab = kle_io.measure_table(kle_io.load_uncertainty(files["uncertainty"]))
    if measure not in tab:
        raise SystemExit(f"measure {measure!r} not in uncertainty_measures.pkl; have e.g. {sorted(tab)[:8]}")
    return np.asarray(tab[measure], float)


def load_inputs(kle_out, kle_run, variant: str, labels, measure: str, acc_threshold: float,
                log=print) -> dict:
    """Records, cached residuals, centroid rows, question groups and the KLE measure.

    labels: a re-judged labels JSON, or None for the run's own SQuAD-F1 accuracy.
    Returns {recs, X (memory-mapped), correct, groups, kle, sig}; `sig` identifies the rows
    and labels a cached energy belongs to.
    """
    recs = kle_io.load_records(kle_out, labels)
    X = np.load(Path(kle_out) / f"resid_{variant}.npy", mmap_mode="r")
    N = X.shape[0]
    assert N == len(recs), f"{N} cached rows but {len(recs)} records"
    acc = np.array([r["accuracy"] for r in recs], float)
    is_ml = np.array([r["is_most_likely"] for r in recs], bool)
    groups = np.array(kle_io.question_groups(recs))
    correct = ~is_ml & (acc > acc_threshold)             # centroid rows: sampled and right
    log(f"{N} generations, {int(correct.sum())} in the centroid, {len(set(groups.tolist()))} questions")
    kle = load_kle(kle_run, measure)
    sig = hashlib.sha256(correct.tobytes() + groups.astype(np.int64).tobytes()).hexdigest()[:16]
    return {"recs": recs, "X": X, "correct": correct, "groups": groups, "kle": kle, "sig": sig}


def featurizer_energies(spec, inp: dict, layers: list, cfg, device, cache=None,
                        recompute: bool = False, batch: int = 128, log=print) -> tuple:
    """Energies of one featurizer at `layers`: ({"loo": [N, L], "full": [N, L]}, meta).

    `cache` (a .npz path) is read if it belongs to the same rows, labels, feature space
    and weights (by content hash), and written otherwise. meta = {space, describe, kind}.
    """
    have = spec_layers(spec, int(cfg.activations.n_layers))
    missing = [l for l in layers if l not in have]
    if missing:
        raise SystemExit(f"featurizer {spec.name!r} has no layer(s) {missing}")
    # what the cached energies belong to: rows, labels, feature space, and the CONTENT of
    # the weights (file hashes, not file names: two files with one name must not collide)
    ident = hashlib.sha256(json.dumps([inp["sig"], spec.opts.get("space"),
                                       featurizer_identity(spec, layers, cfg)]).encode()).hexdigest()[:16]
    load = lambda l: load_featurizer(spec, l, device, need_decoder=False,
                                     verify=cfg.bsf.verify_sha256, cfg=cfg)
    cache = Path(cache) if cache is not None else None
    z = np.load(cache, allow_pickle=False) if cache is not None and cache.exists() and not recompute else None
    if z is not None and str(z["ident"]) == ident and z["layers"].tolist() == layers:
        log(f"{spec.name}: energies from cache")
        return ({"loo": z["E_loo"][:, :len(layers)], "full": z["E_full"][:, :len(layers)]},
                {"space": str(z["space"]), "describe": str(z["describe"]), "kind": spec.kind})
    log(f"{spec.name}: computing energies at layers {layers}")
    f0 = load(layers[0])
    desc = f0.describe
    f0.free()
    E_loo, E_full, space, _ = compute_energies(load, inp["X"], layers, inp["correct"], inp["groups"],
                                               spec.opts.get("space"), batch)
    if cache is not None:
        np.savez(cache, E_loo=E_loo, E_full=E_full, layers=np.array(layers), space=space, ident=ident,
                 describe=desc)
    return {"loo": E_loo, "full": E_full}, {"space": space, "describe": desc, "kind": spec.kind}


def set_metrics(E: dict, cols: list, inp: dict, centroid: str = "loo", idx=None, boot: int = 2000,
                cv_repeats: int = 20, seed: int = 42, acc_threshold: float = 0.5) -> dict:
    """stats.downstream_metrics of one layer set: the row score is the plain mean of the
    energies over the columns `cols`, as in the earlier analysis."""
    g_row = E[centroid][:, cols].mean(1)
    return downstream_metrics(g_row, inp["recs"], inp["kle"], idx, boot, cv_repeats, seed, acc_threshold)


# ------------------------------------------------------------------ reproduction check
TARGETS = {"auroc_energy": 0.7076, "auroc_kle": 0.8666, "auroc_both": 0.8750, "spearman_kle": 0.427}
TARGET_NOTE = ("from the authors' earlier, unpublished analysis (Gemma Scope, layers 23 to 35); "
               "targets for a reproduction, not results of this repository")


def compare_to_targets(point: dict, targets: dict, tol: float) -> dict:
    """{metric: {value, target, diff, ok}} and "match": every metric within `tol`."""
    out = {m: {"value": float(point[m]), "target": float(t), "diff": float(point[m] - t),
               "ok": bool(abs(point[m] - t) <= tol)} for m, t in targets.items()}
    out["match"] = all(v["ok"] for v in out.values())
    return out
