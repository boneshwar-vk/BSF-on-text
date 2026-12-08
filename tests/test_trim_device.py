"""Ways out when a run does not fit on one card: --trim-gemma (the layers of Gemma that
are never run wait on the CPU), --train-device (the dictionaries on another card), the
out-of-memory exit of script 09, and memory checks that go on after a failure.
All on the CPU with a small fake language model."""
import json
import runpy
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

import bsf_text.bsf_train as bt
import bsf_text.config as bc
import bsf_text.plan                    # before any test moves REPO_ROOT
import bsf_text.runtime as rt
from bsf_text.bsf import load_manifest
from bsf_text.bsf_train import harvest, trim_plan, trimmed_gemma
from bsf_text.config import load_config
from bsf_text.memory import GEMMA, OOM_EXIT_CODE
from bsf_text.train_cli import apply_overrides, build_parser

from test_bsf_train import _Tok, _e2e_cfg, _fake_texts
from test_small_card import CTX, D, LM, NL, Tok, _texts

ROOT = Path(__file__).resolve().parents[1]


class Block(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = torch.nn.Linear(d, d)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return (x + 0.3 * torch.tanh(self.lin(x)),)


class Norm(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(d))

    def forward(self, x):
        return x * (1 + self.weight)


class Inner(torch.nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(50, d)
        self.layers = torch.nn.ModuleList(Block(d) for _ in range(n))
        self.norm = Norm(d)


class FakeGemma(torch.nn.Module):
    """Layers, a final norm, and an lm_head tied to the embedding, as in Gemma-2."""

    def __init__(self, d=8, n=5):
        super().__init__()
        self.model = Inner(d, n)
        self.lm_head = torch.nn.Linear(d, 50, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, ids, use_cache=False):
        h = self.model.embed_tokens(ids)
        for b in self.model.layers:
            h = b(h)[0]
        return self.lm_head(self.model.norm(h))


def _spy(model) -> list:
    """Record every .to(device) of the layers, the norm, the embedding and the head."""
    calls = []
    named = [(f"layers.{i}", m) for i, m in enumerate(model.model.layers)]
    named += [("norm", model.model.norm), ("embed_tokens", model.model.embed_tokens), ("lm_head", model.lm_head)]
    for name, mod in named:
        mod.to = (lambda dev, _m=mod, _n=name: (calls.append((_n, str(dev))),
                                                torch.nn.Module.to(_m, dev))[1])
    return calls


def test_trim_plan_is_what_a_cut_forward_never_runs():
    m = FakeGemma(n=5)
    assert [n for n, _ in trim_plan(m, 1)] == ["layers.2", "layers.3", "layers.4", "norm"]
    assert [n for n, _ in trim_plan(m, 4)] == ["norm"]                 # the last layer: only the norm
    ids = torch.randint(3, 50, (2, 6))
    harvest(m, ids, [0, 1])
    assert [b.calls for b in m.model.layers] == [1, 1, 0, 0, 0]        # the forward stops after layer 1
    plain = LM()                                                        # a model without a final norm
    assert [n for n, _ in trim_plan(plain, 0)] == ["layers.1", "layers.2"]


def test_trimmed_modules_move_and_come_back():
    m = FakeGemma(n=5)
    calls = _spy(m)
    ids = torch.randint(3, 50, (2, 6))
    want = harvest(m, ids, [0, 2])
    with trimmed_gemma(m, 2, park="cpu") as info:
        assert calls == [("layers.3", "cpu"), ("layers.4", "cpu"), ("norm", "cpu")]
        got = harvest(m, ids, [0, 2])                                   # the same activations
    assert all(torch.equal(want[l], got[l]) for l in (0, 2))
    home = str(next(m.parameters()).device)
    assert calls[3:] == [("layers.3", home), ("layers.4", home), ("norm", home)]
    assert not any(n in ("embed_tokens", "lm_head") for n, _ in calls)  # the tied matrix stays
    per_layer = sum(p.numel() * p.element_size() for p in m.model.layers[0].parameters())
    norm = m.model.norm.weight.numel() * 4
    assert info["gemma_trimmed_layers"] == 2
    assert info["gemma_trimmed_gib"] == pytest.approx((2 * per_layer + norm) / 2 ** 30)
    assert torch.equal(m(ids), FakeGemma.forward(m, ids))               # whole again


def test_trimmed_modules_come_back_after_an_error():
    m = FakeGemma(n=4)
    calls = _spy(m)
    with pytest.raises(ZeroDivisionError):
        with trimmed_gemma(m, 0):
            1 / 0
    assert [n for n, _ in calls] == ["layers.1", "layers.2", "layers.3", "norm"] * 2
    oom = bt.OOM_ERRORS[0]
    with pytest.raises(oom):
        with trimmed_gemma(m, 2):
            raise oom("CUDA out of memory (simulated)")
    assert len(calls) == 8 + 4                                          # layers.3 and the norm, there and back


def test_trim_refuses_a_model_spread_over_devices():
    m = FakeGemma(n=4)
    m.hf_device_map = {"": 0}
    with trimmed_gemma(m, 1):
        pass                                                            # one device: fine
    m.hf_device_map = {"model.layers.0": 0, "model.layers.3": "cpu"}
    calls = _spy(m)
    with pytest.raises(RuntimeError, match="needs Gemma on one device"):
        with trimmed_gemma(m, 1):
            pass
    assert calls == []                                                  # nothing was moved
    del m.hf_device_map
    m.model.layers[3]._hf_hook = object()
    with pytest.raises(RuntimeError, match="accelerate hooks"):
        with trimmed_gemma(m, 1):
            pass
    assert calls == []


def _group(tmp_path, monkeypatch, name, trim, **kw):
    monkeypatch.setattr(bt, "text_stream", _fake_texts)
    torch.manual_seed(0)
    model = FakeGemma(d=8, n=5)
    calls = _spy(model)
    gemma = SimpleNamespace(model=model, tok=_Tok(), device="cpu")
    cfg, t = _e2e_cfg(tmp_path)
    cfg.seed, t.seed_per_layer, t.trim_gemma = 3, True, trim
    t.auxk = SimpleNamespace(enabled=True, k=None, alpha=None, select="dead")
    t.dead_window_tokens = 64
    run_dir, mpath = tmp_path / name / "bsf", tmp_path / name / "m.json"
    bt.train_group(gemma, [1, 2], cfg, t, run_dir, "run", 32 * 20, mpath, **kw)
    return run_dir, mpath, model, calls


def test_training_with_trim_gives_the_same_weights(tmp_path, monkeypatch, capsys):
    a_dir, a_m, _, a_calls = _group(tmp_path, monkeypatch, "plain", False)
    b_dir, b_m, model, b_calls = _group(tmp_path, monkeypatch, "trim", True)
    out = capsys.readouterr().out
    assert "--trim-gemma: 2 layers above layer 2 and the final norm are on the CPU" in out
    assert a_calls == [] and [n for n, _ in b_calls] == ["layers.3", "layers.4", "norm"] * 2
    assert [b.calls > 0 for b in model.model.layers] == [True, True, True, False, False]
    for l in (1, 2):
        d = f"layer_{l:02d}"
        assert (a_dir / d / "bsf.safetensors").read_bytes() == (b_dir / d / "bsf.safetensors").read_bytes()
        ev_a, ev_b = (json.loads((x / d / "eval.json").read_text()) for x in (a_dir, b_dir))
        assert ev_b["gemma_trimmed_layers"] == 2 and ev_b["gemma_trimmed_gib"] > 0
        assert "gemma_trimmed_layers" not in ev_a and ev_a["nmse"] == ev_b["nmse"]
        log = [json.loads(x) for x in (b_dir / d / "train_log.jsonl").read_text().splitlines()]
        assert all(r["gemma_trimmed_layers"] == 2 for r in log)
    # not part of the run's options: the manifests are interchangeable
    ma, mb = load_manifest(a_m), load_manifest(b_m)
    assert ma["train_opts"] == mb["train_opts"] and "trim_gemma" not in json.dumps(mb)
    assert {l: e["sha256"] for l, e in ma["layers"].items()} == {l: e["sha256"] for l, e in mb["layers"].items()}


def test_a_run_resumes_with_or_without_trim(tmp_path, monkeypatch):
    def interrupted(name, first, second):
        _group(tmp_path, monkeypatch, name, first, max_steps=8)
        return _group(tmp_path, monkeypatch, name, second, resume=True)[0]
    ref = interrupted("ref", False, False)
    for name, first, second in (("on_off", True, False), ("off_on", False, True)):
        got = interrupted(name, first, second)
        for l in (1, 2):
            d = f"layer_{l:02d}"
            assert (ref / d / "bsf.safetensors").read_bytes() == (got / d / "bsf.safetensors").read_bytes(), name


def test_modules_come_back_when_training_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(bt, "make_trainer", lambda *a, **k: (_ for _ in ()).throw(bt.OOM_ERRORS[0]("simulated")))
    with pytest.raises(bt.OOM_ERRORS[0]):
        _group(tmp_path, monkeypatch, "boom", True)
    monkeypatch.undo()
    model = FakeGemma(d=8, n=5)
    calls = _spy(model)
    monkeypatch.setattr(bt, "_train_group", lambda *a, **k: (_ for _ in ()).throw(ValueError("x")))
    cfg, t = _e2e_cfg(tmp_path)
    t.trim_gemma = True
    with pytest.raises(ValueError):
        bt.train_group(SimpleNamespace(model=model, tok=_Tok(), device="cpu"), [0], cfg, t,
                       tmp_path / "r", "r", 320, tmp_path / "m.json")
    assert len(calls) == 2 * 5 and [d for _, d in calls[5:]] == ["cpu"] * 5      # 4 layers and the norm, back home


def test_trainer_device_is_the_configured_one(tmp_path, monkeypatch):
    """bsf.train.device (--train-device) is where the dictionaries, their evaluation and
    the peaks are; Gemma's device is only used for the forward."""
    seen = {}
    real_make, real_eval = bt.make_trainer, bt.evaluate
    monkeypatch.setattr(bt, "make_trainer", lambda l, cfg, t, d, total, dev: (seen.setdefault("trainer", dev), real_make(l, cfg, t, d, total, dev))[1])
    monkeypatch.setattr(bt, "evaluate", lambda m, mu, s, x, dev, bs=4096: (seen.setdefault("eval", dev), real_eval(m, mu, s, x, dev, bs))[1])
    monkeypatch.setattr(bt, "gpu_peaks", lambda dev, gemma_device=None: (seen.setdefault("peaks", (dev, gemma_device)), {})[1])
    monkeypatch.setattr(bt, "text_stream", _fake_texts)
    torch.manual_seed(0)
    gemma = SimpleNamespace(model=FakeGemma(d=8, n=3), tok=_Tok(), device="cpu:0")   # another name for the CPU
    cfg, t = _e2e_cfg(tmp_path)
    t.device = "cpu"
    bt.train_group(gemma, [1], cfg, t, tmp_path / "bsf", "run", 32 * 6, tmp_path / "m.json")
    assert seen == {"trainer": "cpu", "eval": "cpu", "peaks": ("cpu", "cpu:0")}
    cfg = load_config()
    a = build_parser().parse_args(["--train-device", "cuda:1", "--trim-gemma"])
    apply_overrides(cfg, a)
    assert cfg.bsf.train.device == "cuda:1" and cfg.bsf.train.trim_gemma is True
    opts = json.dumps(bt.train_opts(cfg.bsf, cfg.bsf.train))
    assert "cuda" not in opts and "trim" not in opts                    # neither changes a number
    assert GEMMA["n_layers"] == 42


# ------------------------------------------------------------------ script 09 and run_plan
@pytest.fixture
def script09(tmp_path, monkeypatch):
    """scripts/09_train_bsf.py with its outputs under tmp_path and a fake Gemma; returns
    run(name, *flags) -> exit code."""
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
                                norm_tokens=128, seqs_per_forward=4, log_every=50, eval_every=10,
                                ckpt_every=7, dataset="synthetic/generic-text", dataset_config=None)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(conf))

    def run(name, *flags):
        argv = ["--config", tmp_path / "config.yaml", "--run-name", name, "--manifest",
                tmp_path / "results" / f"{name}.json", "--variant", "vanilla", "--n-groups", 12,
                "--group-size", 2, "--l0", 2, "--tokens", 64 * 24, "--seed", 42, "--auxk", *flags]
        monkeypatch.setattr(sys, "argv", ["09_train_bsf.py"] + [str(a) for a in argv])
        try:
            runpy.run_path(str(ROOT / "scripts" / "09_train_bsf.py"), run_name="__main__")
        except SystemExit as e:
            return int(e.code or 0)
        return 0
    run.root = tmp_path
    return run


def test_script_09_trim_and_device_flags(script09, capsys):
    assert script09("plain", "--layers", "0,1") == 0
    capsys.readouterr()
    assert script09("trim", "--layers", "0,1", "--trim-gemma", "--train-device", "cpu") == 0
    out = capsys.readouterr().out
    assert "devices: Gemma on cuda:0, the dictionaries on cpu; --trim-gemma on" in out
    assert "--trim-gemma: 1 layers above layer 1" in out
    for l in (0, 1):
        f = Path("artifacts") / "bsf" / "{}" / f"layer_{l:02d}" / "bsf.safetensors"
        assert (script09.root / str(f).format("plain")).read_bytes() == (script09.root / str(f).format("trim")).read_bytes()


def test_script_09_memory_check_logs_both_halves(script09, capsys):
    """The command shape of a group m preset: 12 steps, every block dead from step 7."""
    assert script09("chk", "--layers", "1", "--layers-per-pass", "1", "--max-steps", "12",
                    "--all-dead-from-step", "7", "--overwrite") == 0
    out = capsys.readouterr().out
    assert "every block counts as dead from step 7 (memory test)" in out and "stopped at step 12/24" in out
    log = [json.loads(x) for x in (script09.root / "artifacts" / "bsf" / "chk" / "layer_01" / "train_log.jsonl").read_text().splitlines()]
    assert [(r["step"], r["phase"], r["n_dead"], r["n_aux"] > 0) for r in log] == [(6, "base", 0, False), (12, "all_dead", 12, True)]


def test_script_09_out_of_memory_exit(script09, monkeypatch, capsys):
    """A CUDA out-of-memory error ends the script with its own exit code and the remedies,
    not with a traceback."""
    def boom(*a, **k):
        raise bt.OOM_ERRORS[0]("CUDA out of memory. Tried to allocate 2.00 GiB (simulated)")
    monkeypatch.setattr(bt, "train_group", boom)
    assert script09("oom", "--layers", "1") == OOM_EXIT_CODE == 12
    out = capsys.readouterr().out
    assert "OUT OF MEMORY on the GPU: CUDA out of memory. Tried to allocate 2.00 GiB" in out
    assert "Remedies, in this order" in out and "--trim-gemma" in out and "--batch-size 32" in out
    assert out.index("--train-device") < out.index("--trim-gemma") < out.index("--auxk-batch-frac") < out.index("--batch-size 32")
    monkeypatch.setattr(bt, "train_group", lambda *a, **k: (_ for _ in ()).throw(ValueError("other")))
    monkeypatch.setattr(sys, "argv", sys.argv)
    with pytest.raises(ValueError):                                     # any other error is not hidden
        script09("other", "--layers", "1")


def test_run_plan_goes_on_after_a_failed_check(tmp_path, monkeypatch, capsys):
    """Group m: every check runs even if one fails; the table has a status per check and
    the exit code is 1. A failing run that is not a check still stops the plan."""
    monkeypatch.setattr(bc, "REPO_ROOT", tmp_path)
    ran = []
    outcome = {"m_s1": 0, "m_s2": OOM_EXIT_CODE, "m_s4": 1, "m_s8": 0, "m_relu_s1": 0, "m_grass_s3": 0}

    def fake_run(cmd, check=False, cwd=None, **kw):
        name = cmd[cmd.index("--run-name") + 1]
        ran.append((name, check))
        code = outcome.get(name, 3)
        if code and check:
            raise subprocess.CalledProcessError(code, cmd)
        d = tmp_path / "artifacts" / "bsf" / name / f"layer_{cmd[cmd.index('--layers') + 1]}"
        d.mkdir(parents=True, exist_ok=True)
        recs = []
        if name != "m_s4":                                              # m_s4 died before its first record
            recs.append({"step": 30, "phase": "base", "gpu_alloc_gib": 40.0, "gpu_reserved_gib": 41.5,
                         "s_per_step": 1.0, "n_dead": 0, "n_aux": 0})
        if code == 0:
            recs.append({"step": 60, "phase": "all_dead", "gpu_alloc_gib": 44.0, "gpu_reserved_gib": 46.25,
                         "s_per_step": 1.5, "n_dead": 131072, "n_aux": 512})
        (d / "train_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        return SimpleNamespace(returncode=code)
    monkeypatch.setattr(subprocess, "run", fake_run)

    def plan(*argv):
        monkeypatch.setattr(sys, "argv", ["run_plan.py", *argv])
        with pytest.raises(SystemExit) as e:
            runpy.run_path(str(ROOT / "scripts" / "run_plan.py"), run_name="__main__")
        return e.value.code, capsys.readouterr().out
    code, out = plan("--group", "m", "--execute", "--trim-gemma", "--auxk-batch-frac", "0.25")
    assert code == 1 and [n for n, _ in ran] == list(outcome) and not any(c for _, c in ran)
    table = out.split("=== memory checks: what was measured ===")[1]
    row = {l.split()[0]: l for l in table.splitlines() if l.startswith("m_")}
    assert row["m_s1"].rstrip().endswith("OK") and "40.0 / 41.5" in row["m_s1"] and "44.0 / 46.2" in row["m_s1"]
    assert "--auxk-batch-frac 0.25 --trim-gemma" in row["m_s1"] and " 2.00 " in row["m_s1"]   # s/step of the second half
    assert row["m_s2"].rstrip().endswith("OUT OF MEMORY") and "40.0 / 41.5" in row["m_s2"] and "- / -" in row["m_s2"]
    assert row["m_s4"].rstrip().endswith("FAILED (exit 1)")
    assert "m_s2 ended with exit code 12; going on" in out and "rm -rf artifacts/bsf/m_s1" in out
    ran.clear()
    outcome["b_topk_s1"] = 1
    with pytest.raises(subprocess.CalledProcessError):                  # not a check: stop there
        plan("--preset", "b_topk_s1", "--preset", "b_bsf_s4", "--execute")
    assert ran == [("b_topk_s1", True)]
