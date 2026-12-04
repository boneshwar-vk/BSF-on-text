"""scripts/00_smoke_test.py --part bsf, run for real on a tiny checkpoint (CPU).

Checks that the gate passes for a BSF and for the ReLU-TopK SAE (whose un-attributed bias
is mu + b_dec, not mu), and that the report it leaves in results/ holds no absolute path.
"""
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

import bsf_text.config as config
from bsf_text.bsf import save_checkpoint, save_manifest, sha256_file
from bsf_text.bsf_train import LayerTrainer, norm_stats

ROOT = Path(__file__).resolve().parents[1]
D, LAYER = 16, 3


@pytest.mark.parametrize("variant,G,S,l0", [("vanilla", 24, 4, 3), ("relu_topk", 64, 1, 6)])
def test_smoke_bsf_part_passes_and_stores_no_absolute_path(tmp_path, monkeypatch, capsys,
                                                           variant, G, S, l0):
    art, res = tmp_path / "artifacts", tmp_path / "results"
    monkeypatch.setattr(config, "ARTIFACTS", art)
    monkeypatch.setattr(config, "RESULTS", res)
    monkeypatch.setattr(config, "DECISIONS", tmp_path / "decisions.log")
    art.mkdir()

    # a briefly trained model, so that relu_topk has b_dec != 0
    torch.manual_seed(0)
    x = torch.randn(2048, D) * 2 + 1
    b = SimpleNamespace(variant=variant, n_groups=G, group_size=S, l0=l0)
    t = SimpleNamespace(lr=3e-3, warmup=0.05, snr=0.0, dead_window_tokens=10_000)
    tr = LayerTrainer(LAYER, b, t, D, total_steps=30, device="cpu")
    tr.set_norm(*norm_stats(x))
    for i in range(30):
        tr.train_step(x[i * 64:(i + 1) * 64])
    if variant == "relu_topk":
        assert float(tr.model.b_dec.detach().abs().max()) > 0
    ldir = art / "bsf" / "run" / f"layer_{LAYER:02d}"
    w = save_checkpoint(ldir, tr.model, tr.variant, tr.kwargs, tr.mu, tr.scale, {"layer": LAYER})
    mpath = res / "manifests" / "run.json"
    save_manifest(mpath, {"run_name": "run", "variant": variant, "n_groups": G, "group_size": S,
                          "l0": l0, "layers": {LAYER: {"dir": str(ldir), "weights": w.name,
                                                       "sha256": sha256_file(w)}}})
    # activations in the layout of --part model: [n_layers, T, d]
    acts = (torch.randn(6, 40, D) * 2 + 1).numpy().astype(np.float16)
    np.savez_compressed(art / "smoke_acts.npz", acts=acts, ids=np.arange(40))

    conf = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    via_flag = variant == "relu_topk"        # this case names the run with --manifest, not the config
    conf["bsf"].update(device="cpu", manifest="results/no_such_manifest.json" if via_flag else str(mpath))
    conf["gates"]["smoke"]["nmse_max"] = 1e9                 # 30 training steps: not a quality gate
    cpath = tmp_path / "tiny.yaml"
    cpath.write_text(yaml.safe_dump(conf))

    monkeypatch.setattr(sys, "argv", ["00_smoke_test.py", "--config", str(cpath), "--part", "bsf",
                                      "--layers", str(LAYER)]
                        + (["--manifest", str(mpath)] if via_flag else []))
    runpy.run_path(str(ROOT / "scripts" / "00_smoke_test.py"), run_name="__main__")   # sys.exit = gate failed

    assert "BSF SMOKE TEST PASSED" in capsys.readouterr().out
    text = (res / "smoke_test.json").read_text()
    rep = json.loads(text)["bsf"]
    assert rep["source"] == "smoke_acts.npz (40 answer tokens)"
    assert str(tmp_path) not in text and str(Path.home()) not in text
    lay = rep["layers"][str(LAYER)]
    assert lay["decode_additivity_rel_err"] < 1e-4 and lay["cdla_additivity_rel_err"] < 1e-3
    assert lay["l0_blocks"] <= l0 + 1e-6
    assert "passed smoke gates" in (tmp_path / "decisions.log").read_text()
