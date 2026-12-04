"""Resuming and re-running a training run: memory held, layer grouping, curve legend."""
import gc
import json
import weakref
from types import SimpleNamespace

import torch

import bsf_text.bsf_train as bt
from bsf_text.plots import plot_training
from bsf_text.train_cli import layer_groups

from test_bsf_train import _Fake, _Tok, _e2e_cfg, _fake_texts


def test_resume_does_not_keep_the_checkpoint_alive(tmp_path, monkeypatch):
    """train_group needs two numbers from a checkpoint. If it kept the loaded dict, a
    second copy of every model's weights would stay on the device for the whole resumed
    run (3.8 GB per layer at 131,072 atoms), which a fresh run does not need."""
    monkeypatch.setattr(bt, "text_stream", _fake_texts)
    torch.manual_seed(0)
    model = _Fake(d=8, n=4)
    model.emb = torch.nn.Embedding(50, 8)
    gemma = SimpleNamespace(model=model, tok=_Tok(), device="cpu")
    cfg, t = _e2e_cfg(tmp_path)
    run_dir, mpath = tmp_path / "bsf" / "run", tmp_path / "results" / "m.json"
    tokens = 32 * 20
    bt.train_group(gemma, [1, 2], cfg, t, run_dir, "run", tokens, mpath, max_steps=8)

    refs, alive = [], []
    load, step = bt.LayerTrainer.load_ckpt, bt.LayerTrainer.train_step

    def spy_load(self, path):
        st = load(self, path)
        refs.append(weakref.ref(st["model"]["W_dec"]))          # the loaded copy of the weights
        return st

    def spy_step(self, xb):
        if not alive:                                           # first step after the resume
            gc.collect()
            alive.append([r() is not None for r in refs])
        return step(self, xb)

    monkeypatch.setattr(bt.LayerTrainer, "load_ckpt", spy_load)
    monkeypatch.setattr(bt.LayerTrainer, "train_step", spy_step)
    bt.train_group(gemma, [1, 2], cfg, t, run_dir, "run", tokens, mpath, resume=True)
    assert len(refs) == 2 and alive == [[False, False]]
    # and the resume itself still works: both layers finished at the full token count
    for l in (1, 2):
        ev = json.loads((run_dir / f"layer_{l:02d}" / "eval.json").read_text())
        assert ev["tokens_trained"] == tokens and ev["rows_consumed"] > 0


def test_layer_groups_keep_their_partners_on_a_rerun():
    layers = [23, 30, 35]
    assert layer_groups(layers, layers, 2) == [[23, 30], [35]]          # fresh run: as before
    assert layer_groups(layers, layers, 1) == [[23], [30], [35]]
    assert layer_groups(list(range(6)), list(range(6)), 4) == [[0, 1, 2, 3], [4, 5]]
    # Layer 23 was finalised, then the run died before layer 30 was: 30 has a checkpoint,
    # 35 has none. They must not be put in one group (train_group refuses a group with
    # partial checkpoints).
    assert layer_groups(layers, [30, 35], 2) == [[30], [35]]
    assert layer_groups(layers, [35], 2) == [[35]]
    assert layer_groups(layers, [], 2) == []
    assert layer_groups(layers, [23, 35], 2) == [[23], [35]]
    assert layer_groups(layers, layers, 0) == [[23], [30], [35]]         # k is at least 1
    # every unfinished layer is trained exactly once
    todo = [1, 2, 5, 6, 7]
    got = layer_groups(list(range(8)), todo, 3)
    assert sorted(l for g in got for l in g) == todo and all(1 <= len(g) <= 3 for g in got)


def test_legend_lists_a_run_that_is_missing_from_the_first_layer(tmp_path, monkeypatch):
    """The sweep runs exist at one layer only; their curves must still be labelled."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    def log(run, layer):
        d = tmp_path / run / f"layer_{layer:02d}"
        d.mkdir(parents=True)
        (d / "train_log.jsonl").write_text("".join(
            json.dumps({"step": i, "tokens": 64 * i, "recon": 1.0 / i, "dead_frac": 0.1}) + "\n"
            for i in range(1, 6)))

    for layer in (23, 30):
        log("three_layers", layer)
    log("layer30_only", 30)
    seen = {}
    save = Figure.savefig

    def spy(self, *a, **k):
        leg = self.axes[0].get_legend()
        seen["labels"] = [x.get_text() for x in leg.get_texts()] if leg else []
        return save(self, *a, **k)

    monkeypatch.setattr(Figure, "savefig", spy)
    runs = {"three_layers": tmp_path / "three_layers", "layer30_only": tmp_path / "layer30_only"}
    plot_training(runs, [23, 30], tmp_path / "fig.png")
    assert seen["labels"] == ["three_layers", "layer30_only"]
