"""One GPU, layer 30 first: `09_train_bsf.py --layers <one>` and then the same command
with all layers must leave the same weights as one call with all layers (with --seed).
The real script is run on a tiny fake language model on the CPU. Also: --dry-run prints
the GPU memory estimate without loading anything."""
import json
import runpy
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

import bsf_text.bsf_train as bt
import bsf_text.config as bc
import bsf_text.runtime as rt
from bsf_text.bsf import load_manifest
from bsf_text.plan import load_plan, table

from test_small_card import CTX, D, LM, NL, Tok, _texts

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """Script 09 with its outputs under tmp_path and a fake Gemma."""
    for name in ("ARTIFACTS", "RESULTS"):
        monkeypatch.setattr(bc, name, tmp_path / name.lower())
    monkeypatch.setattr(bc, "DECISIONS", tmp_path / "decisions.log")
    torch.manual_seed(0)
    gemma = SimpleNamespace(model=LM().eval().requires_grad_(False), tok=Tok(), device="cpu")
    mod = types.ModuleType("bsf_text.model")
    mod.load_gemma = lambda cfg: gemma
    monkeypatch.setitem(sys.modules, "bsf_text.model", mod)
    monkeypatch.setattr(rt, "preflight", lambda *a, **k: 0.0)
    monkeypatch.setattr(bt, "text_stream", _texts)
    conf = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    conf["activations"].update(n_layers=NL, d_model=D)
    conf["bsf"]["train"].update(device="cpu", ctx=CTX, batch_size=64, buffer_tokens=256, eval_tokens=64,
                                norm_tokens=128, seqs_per_forward=4, log_every=5, eval_every=10,
                                ckpt_every=7, dataset="synthetic/generic-text", dataset_config=None)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(conf))

    def run(name, layers, *extra):
        argv = ["--config", tmp_path / "config.yaml", "--run-name", name, "--manifest",
                tmp_path / "results" / f"{name}.json", "--layers", layers, "--variant", "vanilla",
                "--n-groups", 12, "--group-size", 2, "--l0", 2, "--tokens", 64 * 24, *extra]
        monkeypatch.setattr(sys, "argv", ["09_train_bsf.py"] + [str(a) for a in argv])
        try:
            runpy.run_path(str(ROOT / "scripts" / "09_train_bsf.py"), run_name="__main__")
        except SystemExit as e:
            assert not e.code, e.code
        return tmp_path / "artifacts" / "bsf" / name, tmp_path / "results" / f"{name}.json"
    return run


def _weights(run_dir, manifest) -> dict:
    m = load_manifest(manifest)
    return {l: ((run_dir / f"layer_{l:02d}" / e["weights"]).read_bytes(), e["sha256"])
            for l, e in m["layers"].items()}


# the options of the plan's matched pair (seed, AuxK, the paper recipe), small enough for the CPU
PAIR = ("--seed", 42, "--auxk", "--auxk-alpha", 0.03125, "--dead-track", "exact",
        "--dead-window-tokens", 256, "--schedule", "cosine", "--warmup-steps", 3)


@pytest.mark.parametrize("per_pass", [1, 2])
def test_one_layer_first_then_the_rest_equals_one_call(repo, capsys, per_pass):
    opts = PAIR + ("--layers-per-pass", per_pass)
    whole_dir, whole_m = repo("whole", "0,1,2", *opts)
    capsys.readouterr()
    staged_dir, staged_m = repo("staged", "1", *opts)                # the first answer needs layer 1 only
    assert sorted(load_manifest(staged_m)["layers"]) == [1]
    first = _weights(staged_dir, staged_m)[1]
    assert "to train (1): [1]" in capsys.readouterr().out
    repo("staged", "0,1,2", *opts)                                   # the same command, all layers
    assert "to train (2): [0, 2]" in capsys.readouterr().out         # the finished layer is skipped
    got, want = _weights(staged_dir, staged_m), _weights(whole_dir, whole_m)
    assert sorted(got) == sorted(want) == [0, 1, 2]
    assert got[1] == first                                           # and is left untouched
    for l in (0, 1, 2):
        assert got[l][1] == want[l][1] and got[l][0] == want[l][0], f"layer {l} differs"
    assert len({w[1] for w in want.values()}) == 3                   # three different dictionaries
    ms, mw = load_manifest(staged_m), load_manifest(whole_m)
    for k in ("variant", "n_groups", "group_size", "l0", "seed", "train_opts", "train_data"):
        assert ms[k] == mw[k], k
    assert ms["train_opts"]["init_seed"] == "per_layer" and ms["train_opts"]["auxk"]["enabled"]
    for l in (0, 1, 2):                                              # same text rows per layer
        assert ms["layers"][l]["rows_consumed"] == mw["layers"][l]["rows_consumed"]
        a, b = (json.loads((d / f"layer_{l:02d}" / "eval.json").read_text()) for d in (staged_dir, whole_dir))
        assert a["nmse"] == b["nmse"] and a["tokens_trained"] == 64 * 24
    repo("staged", "0,1,2", *opts)                                   # a third call has nothing to do
    assert "nothing to do" in capsys.readouterr().out


def test_staged_commands_of_the_plan_keep_the_run_name():
    """The plan's staged commands: `--layers 30` changes the layers of the training command
    and nothing else, so the later full command continues the same run."""
    plan = load_plan()
    for name in ("b_topk_s1", "b_bsf_s4"):
        full = " ".join(next(r for r in table(plan) if r["name"] == name)["cmd"])
        first = " ".join(next(r for r in table(plan, layers="30") if r["name"] == name)["cmd"])
        assert "--layers 23,30,35" in full and "--seed 42" in full
        assert first == full.replace("--layers 23,30,35", "--layers 30")
        assert f"--run-name {name} " in first


def test_dry_run_prints_the_memory_estimate(monkeypatch, capsys, tmp_path):
    """Pure arithmetic, printed before anything is loaded; the two shapes whose use was
    reported for one card (about 45.6 and 40.2 as nvidia-smi showed them)."""
    for name in ("ARTIFACTS", "RESULTS"):
        monkeypatch.setattr(bc, name, tmp_path / name.lower())
    monkeypatch.setattr(rt, "preflight", lambda *a, **k: pytest.fail("--dry-run must not reach the preflight"))

    def dry(*argv):
        # no --layers-per-pass: the config says 2, but one layer is trained, and counted
        monkeypatch.setattr(sys, "argv", ["09_train_bsf.py", "--dry-run", "--layers", "30",
                                          "--manifest", str(tmp_path / "m.json"), *map(str, argv)])
        with pytest.raises(SystemExit) as e:
            runpy.run_path(str(ROOT / "scripts" / "09_train_bsf.py"), run_name="__main__")
        assert e.value.code == 0
        return capsys.readouterr().out
    S1 = ("--variant", "vanilla", "--n-groups", 131072, "--group-size", 1, "--l0", 32)
    out = dry(*S1)
    assert ("GPU memory estimate: Gemma 17.2 + overhead 3.6 + parameters and Adam 14.0 + step "
            "tensors 10.8 = 45.6 GiB") in out
    assert "not a measurement" in out and "preflight: min_free_gb = auto" in out
    assert "AuxK adds" not in out and "devices: Gemma on cuda:0, the dictionaries on cuda:0" in out
    out = dry(*S1, "--auxk", "--dead-window-tokens", -1)
    assert "AuxK adds up to 5.4 GiB (worst case: every block dead" in out and "51.0 GiB" in out
    assert "every block counts as dead (memory test)" in out
    half = dry(*S1, "--auxk", "--auxk-batch-frac", 0.5, "--min-free-gb", 44)
    assert "AuxK adds up to 0.0 GiB" in half and "aux term on 0.5 of each batch" in half
    assert "preflight: min_free_gb = 44 (a fixed threshold" in half
    out = dry("--variant", "grassmannian", "--n-groups", 43690, "--group-size", 3, "--l0", 11)
    assert "= 40.2 GiB" in out
    # the ways out, as script 09 reports them
    out = dry(*S1, "--auxk", "--trim-gemma", "--all-dead-from-step", 31)
    assert "Gemma 13.2 (11 layers parked on the CPU)" in out and "= 41.5 GiB" in out
    assert "--trim-gemma on" in out and "every block counts as dead from step 31 (memory test)" in out
    out = dry(*S1, "--auxk", "--train-device", "cuda:1")
    assert "Gemma's card 20.3 GiB; the trainer's card" in out and "= 25.3 GiB" in out
    assert "the dictionaries on cuda:1" in out
    out = dry(*S1, "--auxk", "--batch-size", 2048)
    assert "step tensors 5.5 = 40.3 GiB" in out
    assert not (tmp_path / "artifacts" / "bsf").exists()             # nothing was written
    # two layers in one pass: parameters twice, the step tensors once (the layers take turns)
    monkeypatch.setattr(sys, "argv", ["09_train_bsf.py", "--dry-run", "--layers", "23,30,35", "--manifest",
                                      str(tmp_path / "m.json"), *map(str, S1)])
    with pytest.raises(SystemExit):
        runpy.run_path(str(ROOT / "scripts" / "09_train_bsf.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "parameters and Adam (2 layers) 28.0 + step tensors 10.8 = 59.6 GiB" in out
