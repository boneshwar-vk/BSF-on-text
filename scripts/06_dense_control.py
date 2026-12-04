#!/usr/bin/env python
"""THE CONTROL THAT MATTERS MOST. Run this BEFORE reading stage3 numbers.

If a plain dense probe on the same layers lands within ~1 AUC point of HalluSAE,
the SAE machinery is not the source of the gain and the paper's central claim is
not supported by your reproduction.

Each zone layer is read at cfg.data.token_position, exactly as Stage III reads the
SAE features (last answer token, or the mean over answer tokens). --pool concat
(default) concatenates the zone layers into one n_layers x 3584 vector; --pool mean
averages them into a single 3584-d vector instead.

--zone picks the layers (bsf_text):
  bsf       the layers Stage II actually searched (results/stage2_top100.json
            "layers" = BSF zone intersected with trained layers); falls back to
            the results/stage1.json zone range
  original  the original hallusae run's zone (<hallusae_root>/results/stage1.json)
  paper     L23-35
Writes results/dense_control_<zone>.json.
"""
import argparse, json
import numpy as np
from tqdm import tqdm

from bsf_text.config import load_config, acts_dir, data_path
from bsf_text.seeds import seed_everything
from bsf_text.baselines.dense_probe import run_dense_control
from bsf_text.data.build import read_jsonl

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--id-data", required=True)
p.add_argument("--ood-data", required=True)
p.add_argument("--pool", choices=["concat", "mean"], default="concat")
p.add_argument("--zone", choices=["bsf", "original", "paper"], default="bsf")
a = p.parse_args()

cfg = load_config(a.config)
seed_everything(cfg.seed)
if a.zone == "bsf":
    s2 = cfg.paths.results / "stage2_top100.json"
    if s2.exists() and "layers" in json.loads(s2.read_text()):
        layers = json.loads(s2.read_text())["layers"]
    else:
        zone = json.loads((cfg.paths.results / "stage1.json").read_text())["zone"]
        layers = list(range(zone[0], zone[1] + 1))
elif a.zone == "original":
    zone = json.loads((cfg.paths.hallusae_root / "results" / "stage1.json").read_text())["zone"]
    layers = list(range(zone[0], zone[1] + 1))
else:
    layers = list(range(23, 36))
print(f"dense control on --zone {a.zone}: layers {layers}")


def at_position(acts):
    """acts: [n_layers, T, 3584] -> [n_layers, 3584], same position rule as Stage III."""
    acts = acts.astype(np.float32)
    return acts.mean(1) if cfg.data.token_position == "mean" else acts[:, -1]


def load(path):
    path = data_path(cfg, path)
    rows = read_jsonl(path)
    d = acts_dir(cfg, path)
    X = np.stack([at_position(np.load(d / f"{r['id']}.npz")["acts"][layers])
                  for r in tqdm(rows, desc=path.split("/")[-1])])
    return X, np.array([r["label"] for r in rows]), np.array([r["split"] for r in rows])


X, y, sp = load(a.id_data)
Xo, yo, _ = load(a.ood_data)
tr = (sp == "train") | (sp == "val")
res = run_dense_control(X[tr], y[tr], X[sp == "test"], y[sp == "test"], Xo, yo,
                        cfg.seed, a.pool)
res["token_position"] = cfg.data.token_position
res["zone"] = a.zone
res["layers"] = layers
print(json.dumps(res, indent=2))
(cfg.paths.results / f"dense_control_{a.zone}.json").write_text(json.dumps(res, indent=2))
print(f"\nDense control ({res['dim']}-d): ID AUC {res['id']['auc']:.2f} / OOD {res['ood']['auc']:.2f}")
print("Compare against results/stage3.json. Within ~1 AUC point => the BSF adds nothing.")
