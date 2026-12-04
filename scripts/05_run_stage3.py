#!/usr/bin/env python
"""GATE 6 — Stage III probe on the top-k BSF blocks. OOD is strictly zero-shot.

probe.features picks the headline feature map of each selected block g:
  block_norm  ||z_g||          k-d   (default; the analogue of a JumpReLU activation)
  coords      z_g flattened    k*S-d (signed; basis-dependent for Vanilla)
  proj        z_g . u_g        k-d   (u_g = Stage-2 mean contrast direction)
All three are fitted and reported under "variants"; the configured one is the
headline and fills the same top-level keys as hallusae's stage3.json.
"""
import argparse, json
import numpy as np, torch
from tqdm import tqdm

from bsf_text.config import load_config, log_decision, acts_dir, data_path
from bsf_text.seeds import seed_everything
from bsf_text.runtime import preflight
from bsf_text.bsf import (BSFCodec, load_manifest, block_features, feature_dim,
                              PROBE_MODES)
from bsf_text.stage3_probe import fit_probe, evaluate, select_C, sparsity_report
from bsf_text.data.build import read_jsonl
from bsf_text.featurizers import public_path

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--id-data", required=True)
p.add_argument("--ood-data", required=True)
a = p.parse_args()

cfg = load_config(a.config)
seed_everything(cfg.seed)
preflight(cfg.runtime.min_free_gb, 0)
dev = cfg.bsf.device
headline = cfg.probe.features
feature_dim(headline, 1)                              # validates the mode name

s2 = json.loads((cfg.paths.results / "stage2_top100.json").read_text())
sel = s2["selected"]
S = int(s2.get("block_size", sel[0]["block_size"]))
manifest = load_manifest(cfg.bsf.manifest, sorted({f["layer"] for f in sel}))
by_layer = {}
for k, f in enumerate(sel):
    by_layer.setdefault(f["layer"], []).append((k, f["block"]))
dirs = torch.tensor([f["contrast_dir"] for f in sel], dtype=torch.float32)   # [k, S]
print(f"{len(sel)} blocks (S={S}) across {len(by_layer)} layers; headline features={headline}")


def extract(data_path_):
    """Returns {mode: X [N, k * feature_dim(mode)]}, columns grouped by selected block."""
    rows = read_jsonl(data_path_)
    actdir = acts_dir(cfg, data_path_)
    k = len(sel)
    X = {m: np.zeros((len(rows), k, feature_dim(m, S)), dtype=np.float32) for m in PROBE_MODES}
    y = np.array([r["label"] for r in rows])
    splits = np.array([r["split"] for r in rows])
    for l, pairs in tqdm(by_layer.items(), desc=f"extract {data_path_.split('/')[-1]}"):
        codec = BSFCodec.load(manifest["layers"][l], dev, cfg.bsf.verify_sha256)
        ks = [kk for kk, _ in pairs]
        cols = torch.tensor([g for _, g in pairs], device=dev)
        d_l = dirs[ks].to(dev)
        for i, r in enumerate(rows):
            acts = torch.from_numpy(np.load(actdir / f"{r['id']}.npz")["acts"]).float()
            v = acts[l].mean(0) if cfg.data.token_position == "mean" else acts[l, -1]
            zb = codec.encode(v)[cols]                                    # [k_l, S]
            for m in PROBE_MODES:
                got = block_features(zb, m, d_l).reshape(len(ks), -1).cpu().numpy()
                X[m][i, ks] = got
        codec.free()
    return {m: x.reshape(len(rows), -1) for m, x in X.items()}, y, splits


Xs, y, sp = extract(data_path(cfg, a.id_data))
Xos, yo, _ = extract(data_path(cfg, a.ood_data))
tr, va, te = sp == "train", sp == "val", sp == "test"


def run(mode):
    X, Xo = Xs[mode], Xos[mode]
    C, cv_auc, curve = select_C(X[tr | va], y[tr | va], cfg)
    probe = fit_probe(X[tr | va], y[tr | va], cfg, C=C)
    return {"features": mode, "dim": int(X.shape[1]), "C": C, "cv_auc": cv_auc * 100,
            "sparsity": sparsity_report(probe), "id": evaluate(probe, X[te], y[te]),
            "ood": evaluate(probe, Xo, yo), "C_curve": curve}


variants = {m: run(m) for m in PROBE_MODES}
head = variants[headline]
print(f"\n5-fold CV selected C={head['C']:.4g} (cv AUC {head['cv_auc']:.2f})  [paper: C=0.1]")
res = dict(head)
res["variants"] = {m: {k: v for k, v in r.items() if k != "C_curve"} for m, r in variants.items()}
res["paper"] = {"id": {"auc": 92.86, "acc": 82.81, "recall": 80.88},
                "ood": {"auc": 80.44, "acc": 76.20, "recall": 75.60}}
orig = cfg.paths.hallusae_root / "results" / "stage3.json"
if orig.exists():
    o = json.loads(orig.read_text())
    res["original_hallusae"] = {"id": o["id"], "ood": o["ood"], "source": public_path(orig),
                                "note": "Gemma Scope JumpReLU run; may predate review fixes"}
for k in ("id", "ood"):
    m, pp = res[k], res["paper"][k]
    print(f"{k.upper():4s}  AUC {m['auc']:6.2f} (paper {pp['auc']})   "
          f"Acc {m['acc']:6.2f} (paper {pp['acc']})   Rec {m['recall']:6.2f} (paper {pp['recall']})"
          + (f"   [hallusae SAE AUC {res['original_hallusae'][k]['auc']:.2f}]"
             if "original_hallusae" in res else ""))
print("\nall feature maps:")
for m, r in variants.items():
    print(f"  {m:10s} dim={r['dim']:4d}  ID AUC {r['id']['auc']:6.2f}  OOD AUC {r['ood']['auc']:6.2f}"
          f"  nonzero={r['sparsity']['n_nonzero']}")

(cfg.paths.results / "stage3.json").write_text(json.dumps(res, indent=2))
log_decision("GATE 6", f"[{headline}] ID AUC {res['id']['auc']:.2f} / OOD AUC {res['ood']['auc']:.2f}")
print(f"\nOOD was zero-shot: same probe, same {len(sel)} HaluEval-selected blocks, no refit.")
print("Compare with results/dense_control_<zone>.json (06) before reading these numbers.")
