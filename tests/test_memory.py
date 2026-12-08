"""Training memory: AuxK on a sub-batch, peak logging, the estimate and the auto preflight."""
import json
import math
from types import SimpleNamespace

import pytest
import torch

import bsf_text.bsf_train as bt
from bsf_text.auxk import aux_rows, auxk_options, topk_loss
from bsf_text.bsf import build_bsf, check_manifest_compatible, save_manifest, with_opt_defaults
from bsf_text.bsf_train import LayerTrainer, norm_stats, train_opts
from bsf_text.config import load_config
from bsf_text.memory import (GEMMA_LAYER_GIB, GEMMA_WEIGHTS_GIB, MARGIN_GIB, OVERHEAD_GIB,
                             OVERHEAD_TRAIN_GIB, describe, estimate_from_cfg, fitting_batch_frac,
                             group_estimate, oom_message, remedies, train_estimate, verdict,
                             with_options)
from bsf_text.runtime import is_auto, preflight
from bsf_text.train_cli import apply_overrides, build_parser

from test_bsf_train import _Fake, _Tok, _e2e_cfg, _fake_texts

D, G, L0 = 16, 12, 3


def _model(variant="vanilla", S=2, seed=0):
    torch.manual_seed(seed)
    m, _ = build_bsf(variant, D, G, S, L0)
    with torch.no_grad():
        for prm in m.parameters():
            prm.add_(0.05 * torch.randn_like(prm))
        m.normalize_decoder()
    return m


def _x(n=64, seed=1):
    return torch.randn(n, D, generator=torch.Generator().manual_seed(seed))


def _grads(m):
    return {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}


def _dead(*blocks):
    d = torch.zeros(G, dtype=torch.bool)
    d[list(blocks)] = True
    return d


# ------------------------------------------------------------------ AuxK on a sub-batch
@pytest.mark.parametrize("variant,S,select", [("vanilla", 1, "dead"), ("vanilla", 2, "dead"),
                                              ("grassmannian", 2, "dead"), ("relu_topk", 1, "dead"),
                                              ("vanilla", 2, "runner_up")])
def test_batch_frac_one_is_bit_identical(variant, S, select):
    """F = 1.0 takes the code path without the option: same bits, loss and gradients."""
    x, tgt, dead = _x(), _x(seed=2), _dead(1, 4, 7, 9)
    out = []
    for kw in ({}, {"batch_frac": 1.0}):
        m = _model(variant, S)
        recon, aux, fired, n_aux = topk_loss(m, x, tgt, dead, 4, select, **kw)
        (recon + 0.3 * aux).backward()
        out.append((recon.detach(), aux.detach(), fired, n_aux, _grads(m)))
    a, b = out
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
    assert a[3] == b[3] > 0 and a[1] > 0
    assert a[4].keys() == b[4].keys() and all(torch.equal(a[4][k], b[4][k]) for k in a[4])


@pytest.mark.parametrize("variant,S,select", [("vanilla", 1, "dead"), ("vanilla", 2, "dead"),
                                              ("grassmannian", 2, "dead"), ("relu_topk", 1, "dead"),
                                              ("vanilla", 2, "runner_up")])
@pytest.mark.parametrize("frac", [0.25, 0.3, 0.5])
def test_aux_on_sub_batch_is_the_same_formula(variant, S, select, frac):
    """aux(F) on the whole batch == aux of a call on the first ceil(F N) rows alone, with
    the same model and dead mask; recon and fired still use every row."""
    x, tgt, dead = _x(), _x(seed=2), _dead(1, 4, 7, 9)
    nb = math.ceil(frac * len(x))
    assert aux_rows(len(x), frac) == nb
    m = _model(variant, S)
    recon_f, aux_f, fired_f, n_f = topk_loss(m, x, tgt, dead, 4, select, batch_frac=frac)
    recon_1, aux_1, fired_1, n_1 = topk_loss(m, x, tgt, dead, 4, select)
    _, aux_s, _, n_s = topk_loss(m, x[:nb], tgt[:nb], dead, 4, select)
    assert torch.equal(recon_f, recon_1) and torch.equal(fired_f, fired_1)   # main loss: all rows
    assert n_f == n_s == n_1 and aux_f.item() == pytest.approx(aux_s.item(), rel=1e-5)
    assert aux_f.item() != pytest.approx(aux_1.item(), rel=1e-4)             # a different estimate
    # the gradient of the aux term is the sub-batch call's gradient too
    aux_f.backward()
    g_f = _grads(m)
    m.zero_grad()
    topk_loss(m, x[:nb], tgt[:nb], dead, 4, select)[1].backward()
    for k, g in _grads(m).items():
        assert torch.allclose(g_f[k], g, atol=1e-6), k


def test_aux_sub_batch_gradient_reaches_only_dead_blocks():
    S = 2
    m = _model("vanilla", S)
    dead = _dead(4, 7)
    cols = torch.tensor([8, 9, 14, 15])
    live = torch.tensor([c for c in range(G * S) if c not in cols.tolist()])
    recon, aux, _, n_aux = topk_loss(m, _x(), dead=dead, k_aux=8, batch_frac=0.25)
    assert n_aux == 2 and aux.item() > 0
    aux.backward()
    assert m.W_enc.grad[:, cols].abs().sum() > 0 and m.W_dec.grad[cols].abs().sum() > 0
    assert (m.W_enc.grad[:, live] == 0).all() and (m.b_enc.grad[live] == 0).all()
    assert (m.W_dec.grad[live] == 0).all()
    assert aux_rows(64, 1.0) == 64 and aux_rows(64, 0.01) == 1 and aux_rows(3, 0.5) == 2


def test_batch_frac_option_and_cli():
    b = SimpleNamespace(l0=8, group_size=4)
    assert auxk_options(b, SimpleNamespace())["batch_frac"] == 1.0
    t = SimpleNamespace(auxk=SimpleNamespace(enabled=True, batch_frac=0.25))
    assert auxk_options(b, t)["batch_frac"] == 0.25
    for bad in (0, -0.1, 1.5):
        with pytest.raises(ValueError, match="batch_frac"):
            auxk_options(b, SimpleNamespace(auxk=SimpleNamespace(batch_frac=bad)))
    cfg = load_config()
    apply_overrides(cfg, build_parser().parse_args(["--auxk", "--auxk-batch-frac", "0.5",
                                                    "--min-free-gb", "44"]))
    assert train_opts(cfg.bsf, cfg.bsf.train)["auxk"]["batch_frac"] == 0.5
    assert cfg.bsf.train.min_free_gb == "44" and not is_auto(cfg.bsf.train.min_free_gb)
    cfg = load_config()
    apply_overrides(cfg, build_parser().parse_args([]))
    # the default is in force, and is not written: an earlier release reads the same options
    assert auxk_options(cfg.bsf, cfg.bsf.train)["batch_frac"] == 1.0
    assert "batch_frac" not in train_opts(cfg.bsf, cfg.bsf.train)["auxk"]
    assert is_auto(cfg.bsf.train.min_free_gb) and cfg.bsf.train.gemma_gib is None


def _trainer(frac=None, window=512, G_=24, seed=0):
    b = SimpleNamespace(variant="vanilla", n_groups=G_, group_size=2, l0=2)
    ax = SimpleNamespace(enabled=True, k=8, alpha=None, select="dead")
    if frac is not None:
        ax.batch_frac = frac
    t = SimpleNamespace(lr=3e-3, warmup=0.05, snr=0.0, dead_window_tokens=window, batch_size=128,
                        dead_track="exact", auxk=ax)
    torch.manual_seed(seed)
    return LayerTrainer(0, b, t, D, total_steps=40, device="cpu")


def _train_data(n=4096):
    g = torch.Generator().manual_seed(0)
    return torch.randn(n, D, generator=g) * 2 + 1.0


def test_trainer_default_equals_batch_frac_one_and_resume_refuses_another(tmp_path):
    x = _train_data()
    a, b_, c = _trainer(None, window=-1), _trainer(1.0, window=-1), _trainer(0.25, window=-1)
    for tr in (a, b_, c):
        tr.set_norm(*norm_stats(x))
        for i in range(6):
            info = tr.train_step(x[i * 128:(i + 1) * 128])
        assert info["n_dead"] == 24 and info["n_aux"] == 8        # window -1: every block, every step
    for k, v in a.model.state_dict().items():
        assert torch.equal(v, b_.model.state_dict()[k]), k        # default == 1.0, bit for bit
    assert not torch.equal(a.model.W_enc, c.model.W_enc)          # 0.25 is a different estimate
    assert a.train_opts == b_.train_opts and c.train_opts["auxk"]["batch_frac"] == 0.25
    c.save_ckpt(tmp_path / "c.pt", {"rows_consumed": 1})
    with pytest.raises(RuntimeError, match="different options"):
        _trainer(1.0, window=-1).load_ckpt(tmp_path / "c.pt")
    with pytest.raises(RuntimeError, match="different options"):
        _trainer(0.5, window=-1).load_ckpt(tmp_path / "c.pt")
    assert _trainer(0.25, window=-1).load_ckpt(tmp_path / "c.pt")["step"] == 6
    # a checkpoint without the key (every release but one writes it so at F = 1) counts as
    # 1.0, and so does one that carries the key at 1.0 (the release that always wrote it)
    st = a.state({"rows_consumed": 1})
    assert "batch_frac" not in st["train_opts"]["auxk"]
    torch.save(st, tmp_path / "old.pt")
    st["train_opts"] = dict(st["train_opts"], auxk=dict(st["train_opts"]["auxk"], batch_frac=1.0))
    torch.save(st, tmp_path / "with_key.pt")
    for name in ("old.pt", "with_key.pt"):
        assert _trainer(None, window=-1).load_ckpt(tmp_path / name)["step"] == 6
        assert _trainer(1.0, window=-1).load_ckpt(tmp_path / name)["step"] == 6
        with pytest.raises(RuntimeError, match="different options"):
            _trainer(0.25, window=-1).load_ckpt(tmp_path / name)


# train_opts of an AuxK run exactly as the release before these options wrote them
EARLIER = {"lr": 1e-3, "batch_size": None, "schedule": "onecycle", "warmup": 0.05, "lr_end": 1e-5,
           "warmup_steps": 2000, "snr": 0.0, "dead_track": "exact", "dead_window_tokens": 10_000_000,
           "init_seed": "global", "auxk": {"enabled": True, "k": 256, "alpha": 0.25, "select": "dead"}}


def test_default_options_are_stored_as_an_earlier_release_stored_them(tmp_path):
    """A run made with the defaults must be accepted by the earlier release, which compares
    train_opts exactly: no key may be added while it has its default (auxk.batch_frac 1.0,
    no all_dead_from_step). Manifests of either form stay compatible here."""
    b = SimpleNamespace(l0=2, group_size=2)
    opts = train_opts(b, SimpleNamespace(lr=1e-3, auxk=SimpleNamespace(enabled=True)))
    assert opts == EARLIER
    assert train_opts(b, SimpleNamespace(lr=1e-3, auxk=SimpleNamespace(enabled=True, batch_frac=1.0))) == EARLIER
    with_key = dict(EARLIER, auxk=dict(EARLIER["auxk"], batch_frac=1.0))   # the one release that wrote it
    half = train_opts(b, SimpleNamespace(lr=1e-3, auxk=SimpleNamespace(enabled=True, batch_frac=0.5)))
    assert half["auxk"]["batch_frac"] == 0.5
    forced = train_opts(b, SimpleNamespace(lr=1e-3, all_dead_from_step=31,
                                           auxk=SimpleNamespace(enabled=True)))
    assert forced == dict(EARLIER, all_dead_from_step=31)
    path = tmp_path / "m.json"
    for stored in (EARLIER, with_key):
        save_manifest(path, {"run_name": "r", "seed": 1, "train_opts": stored, "layers": {}})
        check_manifest_compatible(path, {"run_name": "r", "seed": 1, "train_opts": opts})
        for other in (half, forced):
            with pytest.raises(RuntimeError, match="train_opts"):
                check_manifest_compatible(path, {"run_name": "r", "seed": 1, "train_opts": other})
    assert with_opt_defaults(EARLIER) == with_opt_defaults(with_key) and with_opt_defaults("x") == "x"
    assert "batch_frac" not in EARLIER["auxk"]                     # the input is not modified
    # a manifest that carries the key is rewritten without it by the next finished layer
    from bsf_text.bsf import load_manifest, update_manifest
    save_manifest(path, {"run_name": "r", "seed": 1, "train_opts": with_key, "layers": {}})
    update_manifest(path, {"run_name": "r", "seed": 1, "train_opts": opts}, 3, {"dir": "x"})
    assert load_manifest(path)["train_opts"] == EARLIER


def test_sub_batch_uses_a_mask_not_a_gather():
    """With F < 1 the aux term reconstructs with a mask over all blocks. Many blocks, few of
    them dead: the result is still the F = 1 formula on the sub-batch."""
    torch.manual_seed(0)
    G_, S = 96, 2
    m, _ = build_bsf("vanilla", D, G_, S, 3)
    dead = torch.zeros(G_, dtype=torch.bool)
    dead[[5, 40, 77]] = True
    x = torch.randn(64, D)
    _, aux_f, _, n_f = topk_loss(m, x, None, dead, 2, "dead", batch_frac=0.25)
    _, aux_s, _, n_s = topk_loss(m, x[:16], None, dead, 2, "dead")
    assert n_f == n_s == 2 and aux_f.item() == pytest.approx(aux_s.item(), rel=1e-6)
    aux_f.backward()
    cols = torch.tensor([10, 11, 80, 81, 154, 155])
    live = torch.tensor([c for c in range(G_ * S) if c not in cols.tolist()])
    assert m.W_dec.grad[cols].abs().sum() > 0 and (m.W_dec.grad[live] == 0).all()
    assert (m.W_enc.grad[:, live] == 0).all()


def test_all_dead_from_step_switches_once(tmp_path, monkeypatch):
    """The memory check: normal steps first (nothing is dead), then every block counts as
    dead. The log has a record on the last normal step and marks the two halves."""
    x = _train_data()
    b = SimpleNamespace(variant="vanilla", n_groups=24, group_size=2, l0=2)
    ax = SimpleNamespace(enabled=True, k=8, alpha=None, select="dead")
    t = SimpleNamespace(lr=3e-3, warmup=0.05, snr=0.0, dead_window_tokens=10 ** 9, batch_size=128,
                        dead_track="exact", auxk=ax, all_dead_from_step=4)
    torch.manual_seed(0)
    tr = LayerTrainer(0, b, t, D, total_steps=40, device="cpu")
    tr.set_norm(*norm_stats(x))
    seen = [tr.train_step(x[i * 128:(i + 1) * 128]) for i in range(6)]
    assert [s["n_dead"] for s in seen] == [0, 0, 0, 24, 24, 24]
    assert [s["n_aux"] for s in seen] == [0, 0, 0, 8, 8, 8]
    assert tr.train_opts["all_dead_from_step"] == 4
    tr.save_ckpt(tmp_path / "c.pt", {"rows_consumed": 1})
    t2 = SimpleNamespace(**{**vars(t), "all_dead_from_step": None})
    with pytest.raises(RuntimeError, match="different options"):      # not the same run without it
        LayerTrainer(0, b, t2, D, total_steps=40, device="cpu").load_ckpt(tmp_path / "c.pt")
    # through train_group: phases in the log, one extra record on the last normal step
    monkeypatch.setattr(bt, "text_stream", _fake_texts)
    torch.manual_seed(0)
    model = _Fake(d=8, n=4)
    model.emb = torch.nn.Embedding(50, 8)
    gemma = SimpleNamespace(model=model, tok=_Tok(), device="cpu")
    cfg, tc = _e2e_cfg(tmp_path)
    tc.auxk, tc.log_every, tc.all_dead_from_step = SimpleNamespace(enabled=True, k=None, alpha=None, select="dead"), 50, 8
    bt.train_group(gemma, [1], cfg, tc, tmp_path / "bsf" / "run", "run", 32 * 20, tmp_path / "m.json", max_steps=12)
    log = [json.loads(l) for l in (tmp_path / "bsf" / "run" / "layer_01" / "train_log.jsonl").read_text().splitlines()]
    assert [(r["step"], r["phase"], r["n_dead"] > 0) for r in log] == [(7, "base", False), (12, "all_dead", True)]
    cli = load_config()
    apply_overrides(cli, build_parser().parse_args(["--auxk", "--all-dead-from-step", "31"]))
    assert cli.bsf.train.all_dead_from_step == 31
    with pytest.raises(ValueError):
        apply_overrides(load_config(), build_parser().parse_args(["--all-dead-from-step", "0"]))


def test_dead_window_minus_one_marks_every_block_dead():
    x = _train_data()
    tr = _trainer(None, window=-1)
    tr.set_norm(*norm_stats(x))
    assert bool(tr.dead_mask().all()) and tr.dead_frac() == 1.0   # before the first step too
    for i in range(3):
        info = tr.train_step(x[i * 128:(i + 1) * 128])
        assert info["n_dead"] == 24 and info["n_aux"] == 8 and info["aux"] > 0
    zero = _trainer(None, window=0)             # 0: only the blocks that did not just fire
    zero.set_norm(*norm_stats(x))
    assert zero.train_step(x[:128])["n_dead"] == 0                # nothing is dead before step 1
    with torch.no_grad():
        fired = (zero.model.encode((x[:128] - zero.mu) * zero.scale).norm(dim=-1) > 0).any(0)
    zero.last_fire[:] = 0
    zero.last_fire[fired] = zero.tokens
    assert zero.train_step(x[128:256])["n_dead"] == int((~fired).sum()) < 24


# ------------------------------------------------------------------ peak logging
def _run(tmp_path, monkeypatch, peaks, max_steps=None):
    monkeypatch.setattr(bt, "text_stream", _fake_texts)
    if peaks is not None:
        monkeypatch.setattr(bt, "gpu_peaks", lambda dev, gemma_device=None: dict(peaks))
    torch.manual_seed(0)
    model = _Fake(d=8, n=4)
    model.emb = torch.nn.Embedding(50, 8)
    gemma = SimpleNamespace(model=model, tok=_Tok(), device="cpu")
    cfg, t = _e2e_cfg(tmp_path)
    run_dir, mpath = tmp_path / "bsf" / "run", tmp_path / "results" / "m.json"
    bt.train_group(gemma, [1], cfg, t, run_dir, "run", 32 * 10, mpath, max_steps=max_steps)
    d = run_dir / "layer_01"
    log = [json.loads(x) for x in (d / "train_log.jsonl").read_text().splitlines()]
    return d, log


def test_peaks_are_logged_and_stored(tmp_path, monkeypatch, capsys):
    peaks = {"gpu_alloc_gib": 41.25, "gpu_reserved_gib": 44.5}
    d, log = _run(tmp_path, monkeypatch, peaks)
    assert all(r["gpu_alloc_gib"] == 41.25 and r["gpu_reserved_gib"] == 44.5 for r in log)
    assert all(r["s_per_step"] > 0 for r in log)
    ev = json.loads((d / "eval.json").read_text())
    assert ev["gpu_alloc_gib"] == 41.25 and ev["gpu_reserved_gib"] == 44.5
    assert "peak GPU memory 41.2 GiB allocated, 44.5 GiB reserved" in capsys.readouterr().out


def test_peaks_of_a_separate_gemma_card_are_logged_too(tmp_path, monkeypatch, capsys):
    peaks = {"gpu_alloc_gib": 22.0, "gpu_reserved_gib": 24.0, "gemma_gpu_alloc_gib": 18.0,
             "gemma_gpu_reserved_gib": 19.5}
    d, log = _run(tmp_path, monkeypatch, peaks)
    assert log[-1]["gemma_gpu_reserved_gib"] == 19.5 and log[-1]["gpu_reserved_gib"] == 24.0
    out = capsys.readouterr().out
    assert "24.0 GiB reserved on the training device; Gemma's device 18.0 / 19.5 GiB" in out


def test_max_steps_stop_prints_the_peaks(tmp_path, monkeypatch, capsys):
    _, log = _run(tmp_path, monkeypatch, {"gpu_alloc_gib": 30.0, "gpu_reserved_gib": 33.0}, max_steps=5)
    out = capsys.readouterr().out
    assert "stopped at step 5/10 (--max-steps)" in out and "33.0 GiB reserved" in out
    assert log[-1]["step"] == 5 and log[-1]["gpu_reserved_gib"] == 33.0


def test_no_gpu_fields_on_cpu(tmp_path, monkeypatch):
    d, log = _run(tmp_path, monkeypatch, None)
    assert bt.gpu_peaks("cpu") == {} and bt.gpu_peaks("cuda:0", "cuda:1") == {}     # no CUDA here
    assert all("gpu_alloc_gib" not in r and "s_per_step" in r and "phase" not in r for r in log)
    assert "gpu_alloc_gib" not in json.loads((d / "eval.json").read_text())


def test_logging_does_not_change_the_weights(tmp_path, monkeypatch):
    a, _ = _run(tmp_path / "a", monkeypatch, {"gpu_alloc_gib": 1.0, "gpu_reserved_gib": 2.0})
    b, _ = _run(tmp_path / "b", monkeypatch, None)
    assert (a / "bsf.safetensors").read_bytes() == (b / "bsf.safetensors").read_bytes()


# ------------------------------------------------------------------ estimate and preflight
GIB = 2 ** 30
FULL = dict(d=3584, batch_size=4096, layers_per_pass=1)


def _est(variant="vanilla", G=131072, S=1, auxk=True, **kw):
    return train_estimate(variant, n_groups=G, group_size=S, auxk=auxk, **{**FULL, **kw})


def test_estimate_matches_the_two_reported_readings():
    """Reported for one card with 47.7 (nvidia-smi, GiB): 131,072 x 1 at batch 4096, one
    layer per pass, about 45.6 with AuxK idle; Grassmannian 43,690 x 3 about 40.2. Two
    numbers of the estimate were fitted to these, so this only pins the arithmetic."""
    s1 = _est()
    assert GEMMA_WEIGHTS_GIB == pytest.approx(9_241_705_984 * 2 / GIB) == pytest.approx(17.21, abs=0.01)
    assert GEMMA_LAYER_GIB == pytest.approx(0.369, abs=0.001)
    assert s1["params_gib"] == pytest.approx(131072 * 3584 * 32 / GIB) == pytest.approx(14.0)
    assert s1["base_gib"] == pytest.approx(45.6, abs=0.05)
    assert s1["certain_gib"] == pytest.approx(GEMMA_WEIGHTS_GIB + OVERHEAD_GIB + 14.0)
    assert s1["worst_gib"] == pytest.approx(s1["base_gib"] + s1["auxk_worst_gib"])
    gr = _est("grassmannian", 43690, 3, auxk=False)
    assert gr["params_gib"] == pytest.approx(131070 * 3584 * 16 / GIB)     # tied: one matrix
    assert gr["base_gib"] == pytest.approx(40.2, abs=0.05) and gr["auxk_worst_gib"] == 0.0
    text = describe(s1)
    assert "= 45.6 GiB" in text and "AuxK adds up to 5.4 GiB" in text and "not a measurement" in text
    assert "AuxK" not in describe(gr)


def test_estimate_scales_the_right_terms():
    s1 = _est()
    # layers of one pass take their steps in turn: parameters per layer, step tensors once
    two = _est(layers_per_pass=2)
    assert two["params_gib"] == pytest.approx(2 * s1["params_gib"]) and two["step_gib"] == s1["step_gib"]
    assert two["base_gib"] == pytest.approx(s1["base_gib"] + s1["params_gib"])
    # the batch changes the step tensors, not the parameters
    big, half = _est(batch_size=8192), _est(batch_size=2048)
    assert big["params_gib"] == s1["params_gib"] and big["step_gib"] == pytest.approx(2 * s1["step_gib"], rel=0.02)
    assert half["step_gib"] < 0.55 * s1["step_gib"]
    # larger blocks have fewer [N, G] tensors: a smaller step at the same number of atoms
    steps = [_est(G=131072 // S, S=S)["step_gib"] for S in (1, 2, 4, 8)]
    assert steps == sorted(steps, reverse=True) and steps[0] > 1.8 * steps[2]
    assert _est("relu_topk")["base_gib"] == s1["base_gib"]
    # the trim and the separate card
    trim = _est(trimmed_layers=11)
    assert trim["base_gib"] == pytest.approx(s1["base_gib"] - 11 * GEMMA_LAYER_GIB)
    assert with_options(trim, trimmed_layers=0)["base_gib"] == pytest.approx(s1["base_gib"])
    sep = _est(separate_device=True)
    assert sep["gemma_dev_gib"] == pytest.approx(GEMMA_WEIGHTS_GIB + OVERHEAD_GIB - OVERHEAD_TRAIN_GIB)
    assert sep["base_gib"] == pytest.approx(OVERHEAD_TRAIN_GIB + s1["params_gib"] + s1["step_gib"])
    assert sep["gemma_dev_gib"] + sep["base_gib"] == pytest.approx(s1["base_gib"])
    assert "Gemma's card 20.3 GiB" in describe(sep) and "trainer's card" in describe(sep)
    assert _est(G=8, batch_size=64, gemma_gib=1.0)["gemma_gib"] == 1.0


def test_batch_frac_has_a_floor_in_the_estimate():
    """--auxk-batch-frac lowers the worst case of AuxK, but not to zero and not in
    proportion: below some F the estimate stops falling."""
    for S in (1, 2, 4, 8):
        w = [_est(G=131072 // S, S=S, auxk_batch_frac=f)["auxk_worst_gib"] for f in (1.0, 0.99, 0.5, 0.25, 0.1, 0.01)]
        assert w == sorted(w, reverse=True), S
        assert w[0] > w[1] + 3.0, S                    # F < 1 uses a mask instead of a gather
        assert w[3] == w[4] == w[5], S                 # the floor
    assert _est(G=32768, S=4, auxk_batch_frac=0.01)["auxk_worst_gib"] == pytest.approx(0.72, abs=0.05)
    assert _est("grassmannian", 43690, 3, auxk_batch_frac=0.01)["auxk_worst_gib"] == pytest.approx(2.1, abs=0.1)
    assert _est(auxk_batch_frac=0.25)["auxk_worst_gib"] == 0.0     # S = 1: under the main phase
    ru = _est(G=32768, S=4, auxk_select="runner_up")
    assert 0 < ru["auxk_worst_gib"] < _est(G=32768, S=4)["auxk_worst_gib"]


def test_estimate_from_config_and_flags():
    def cfg_of(*argv):
        cfg = load_config()
        apply_overrides(cfg, build_parser().parse_args(
            ["--variant", "vanilla", "--n-groups", "131072", "--group-size", "1", "--l0", "32",
             "--auxk", *argv]))
        return cfg
    est = estimate_from_cfg(cfg_of("--layers-per-pass", "1", "--auxk-batch-frac", "0.1"))
    assert est["atoms"] == 131072 and est["layers_per_pass"] == 1 and est["auxk"]
    assert est["auxk_batch_frac"] == 0.1 and not est["separate_device"] and est["trimmed_layers"] == 0
    # one layer is one layer, whatever layers_per_pass says (the config default is 2)
    cfg = cfg_of()
    assert int(cfg.bsf.train.layers_per_pass) == 2
    assert group_estimate(cfg, [[30]])["layers_per_pass"] == 1
    assert group_estimate(cfg, [[23, 30], [35]])["layers_per_pass"] == 2
    assert group_estimate(cfg, [[30]])["base_gib"] == pytest.approx(45.6, abs=0.05)
    # --trim-gemma: the deepest layer of the group decides; the worst group is reported
    trim = cfg_of("--layers-per-pass", "1", "--trim-gemma")
    assert estimate_from_cfg(trim, 1, 30)["trimmed_layers"] == 11
    assert estimate_from_cfg(trim, 1, None)["trimmed_layers"] == 0
    worst = group_estimate(trim, [[23], [30], [35]])
    assert worst["deepest_layer"] == 35 and worst["trimmed_layers"] == 6
    assert worst["base_gib"] == pytest.approx(45.6 - 6 * GEMMA_LAYER_GIB, abs=0.05)
    # --train-device
    sep = cfg_of("--layers-per-pass", "1", "--train-device", "cuda:1")
    assert sep.bsf.train.device == "cuda:1" and estimate_from_cfg(sep)["separate_device"]
    assert not estimate_from_cfg(cfg_of("--train-device", "cuda:0"))["separate_device"]
    cfg.bsf.train.gemma_gib = 10.0
    assert estimate_from_cfg(cfg)["gemma_gib"] == 10.0


def test_verdict_rules():
    est = dict(_est(), deepest_layer=30, n_layers=42)                # 34.8 / 45.6 / 51.0
    assert verdict(est, 30.0)[0] == "refuse" and "cannot fit" in verdict(est, 30.0)[1]
    kind, msg = verdict(est, 40.0)
    assert kind == "warn_base" and "--group m" in msg and "Remedies, in this order" in msg
    kind, msg = verdict(est, 47.3)
    assert kind == "warn_auxk" and "--group m --execute" in msg
    order = [msg.index(o) for o in ("--train-device cuda:1", "--trim-gemma", "--auxk-batch-frac", "--batch-size 2048")]
    assert order == sorted(order)                                      # the remedies, in this order
    assert "at least 11, above layer 30" in msg and "no number changes" in msg
    assert "a recipe change" in msg and "floor that does not depend on F" in msg
    assert verdict(est, 80.0)[0] == "ok"
    assert verdict(est, est["worst_gib"] + MARGIN_GIB - 0.1)[0] == "tight"
    plain = _est(auxk=False)                                           # no AuxK: no AuxK warning
    assert verdict(plain, 47.7)[0] == "ok" and fitting_batch_frac(plain, 47.7) is None
    assert verdict(plain, 46.0)[0] == "tight"
    assert "--auxk-batch-frac" not in verdict(plain, 40.0)[1]
    # a trainer on its own card is judged by its own need
    sep = dict(_est(separate_device=True), deepest_layer=30, n_layers=42)
    assert verdict(sep, 40.0)[0] == "ok" and verdict(sep, 10.0)[0] == "refuse"
    assert "--train-device" not in verdict(sep, 26.0)[1]


def test_a_batch_frac_is_offered_only_if_it_fits():
    """If the floor of the aux term alone exceeds the room, no F 'fits': the message must
    not say so. It shows what F = 0.25 gives and the other remedies."""
    est = dict(_est(), deepest_layer=30, n_layers=42)
    assert fitting_batch_frac(est, 51.5) == 0.99                       # (F = 1 fits there as well)
    f = fitting_batch_frac(est, 46.5)                                  # the largest that fits
    assert 0.5 < f < 0.99
    assert with_options(est, auxk_batch_frac=f)["worst_gib"] <= 46.5 < with_options(est, auxk_batch_frac=f + 0.01)["worst_gib"]
    assert fitting_batch_frac(est, 45.0) is None                       # below the base: no F helps
    rem = {o.split()[0]: (o, e) for o, _, e in remedies(est, 48.5)}
    fm = fitting_batch_frac(est, 48.5, MARGIN_GIB)                      # the remedy leaves the margin
    assert rem["--auxk-batch-frac"][0] == f"--auxk-batch-frac {fm:g}" and fm < fitting_batch_frac(est, 48.5)
    assert rem["--auxk-batch-frac"][1]["worst_gib"] + MARGIN_GIB <= 48.5
    msg = verdict(est, 46.0)[1]                                         # 0.4 GiB above the base
    line = next(l for l in msg.splitlines() if "--auxk-batch-frac" in l)
    assert "--auxk-batch-frac 0.25" in line and "tight" in line and ": fits" not in line
    g = dict(_est("grassmannian", 43690, 3), deepest_layer=30, n_layers=42)   # floor 2.1 GiB
    line = next(l for l in verdict(g, 41.0)[1].splitlines() if "--auxk-batch-frac" in l)
    assert "does not fit alone" in line and "42.3" in line
    assert "The card has 47.7 GiB" in oom_message(est, 47.7) and "--trim-gemma" in oom_message(est, 47.7)
    assert "Remedies" in oom_message(est)


def test_preflight_auto_with_a_fake_card(capsys):
    est = dict(_est(), deepest_layer=30, n_layers=42)
    card = lambda free: (lambda dev: (int(free * GIB), int(47.7 * GIB)))
    with pytest.raises(RuntimeError, match="cannot fit"):
        preflight("auto", 0, estimate=est, mem_info=card(30.0))
    assert preflight("auto", 0, estimate=est, mem_info=card(47.7)) == pytest.approx(47.7)
    out = capsys.readouterr().out
    assert "WARNING" in out and "--group m --execute" in out and "--trim-gemma" in out and "GiB free" in out
    preflight(None, 0, estimate=est, mem_info=card(40.0))                      # None = auto
    assert "before AuxK" in capsys.readouterr().out
    preflight("auto", 0, estimate=est, mem_info=card(79.0))
    out = capsys.readouterr().out
    assert "OK" in out and "WARNING" not in out
    with pytest.raises(ValueError):
        preflight("auto", 0, mem_info=card(47.7))                              # auto needs the estimate
    # a number keeps the old rule: refuse below it, nothing else, the estimate is not consulted
    with pytest.raises(RuntimeError, match="need 70"):
        preflight(70, 0, estimate=est, mem_info=card(47.7))
    assert preflight("44", 0, estimate=est, mem_info=card(47.7)) == pytest.approx(47.7)
    assert preflight(22.0, 0, mem_info=card(30.0)) == pytest.approx(30.0)
    assert "WARNING" not in capsys.readouterr().out
    assert is_auto("auto") and is_auto(" AUTO ") and is_auto(None) and not is_auto(70) and not is_auto("44")


def test_preflight_checks_each_card_for_a_separate_trainer(capsys):
    from bsf_text.runtime import device_index
    est = dict(_est(separate_device=True), deepest_layer=30, n_layers=42)       # Gemma 20.3; trainer 25.3 / 30.7
    cards = lambda free0, free1: (lambda dev: (int((free0, free1)[dev] * GIB), int(47.7 * GIB)))
    assert preflight("auto", 0, estimate=est, mem_info=cards(47.0, 47.0), train_device="cuda:1") == pytest.approx(47.0)
    out = capsys.readouterr().out
    assert "GPU0 (Gemma): 47.0/47.7 GiB free, estimate 20.3 GiB — OK." in out
    assert "GPU1 (trainer): 47.0/47.7 GiB free — OK." in out and "WARNING" not in out
    with pytest.raises(RuntimeError, match="GPU0.*Gemma needs about 20.3"):
        preflight("auto", 0, estimate=est, mem_info=cards(15.0, 47.0), train_device="cuda:1")
    with pytest.raises(RuntimeError, match="GPU1.*cannot fit"):
        preflight("auto", 0, estimate=est, mem_info=cards(47.0, 12.0), train_device="cuda:1")
    preflight("auto", 0, estimate=est, mem_info=cards(47.0, 28.0), train_device="cuda:1")
    out = capsys.readouterr().out
    assert "GPU1 (trainer): 28.0/47.7 GiB free — WARNING." in out and "--train-device" not in out.split("GPU1")[1]
    assert device_index("cuda:1") == 1 and device_index("cuda") == 0 and device_index(2) == 2
    with pytest.raises(ValueError):
        device_index("cpu")


def test_configs_default_to_auto():
    from pathlib import Path
    for p in sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml")):
        t = load_config(p).bsf.train
        assert is_auto(t.min_free_gb) and t.gemma_gib is None and t.trim_gemma is False, p.name
        assert t.auxk.batch_frac == 1.0 and t.device == "cuda:0", p.name


def test_trim_remedy_is_judged_by_the_deepest_group():
    """A run over layers 23, 30 and 35: the --trim-gemma remedy must give the estimate of
    the run WITH the option (layer 35, least to park), not of the first group (layer 23)."""
    def cfg_of(*argv):
        cfg = load_config()
        apply_overrides(cfg, build_parser().parse_args(
            ["--variant", "vanilla", "--n-groups", "131072", "--group-size", "1", "--l0", "32",
             "--auxk", *argv]))
        return cfg
    for lpp, groups in (("1", [[23], [30], [35]]), ("2", [[23, 30], [35]]), ("1", [[23], [35]])):
        est = group_estimate(cfg_of("--layers-per-pass", lpp), groups)
        rem = {o.split()[0]: e for o, _, e in remedies(est, 47.3)}
        with_trim = group_estimate(cfg_of("--layers-per-pass", lpp, "--trim-gemma"), groups)
        assert rem["--trim-gemma"]["worst_gib"] == pytest.approx(with_trim["worst_gib"])
        assert rem["--trim-gemma"]["base_gib"] == pytest.approx(with_trim["base_gib"])
        sep = group_estimate(cfg_of("--layers-per-pass", lpp, "--train-device", "cuda:1"), groups)
        assert rem["--train-device"]["worst_gib"] == pytest.approx(sep["worst_gib"])
        # nothing to gain from trimming on the trainer's own card
        assert not any(o.startswith("--trim-gemma") for o, _, _ in remedies(sep, 10.0))
    est = group_estimate(cfg_of("--layers-per-pass", "1"), [[23], [30], [35]])
    assert est["deepest_layer"] == 35
    assert "above layer 35" in oom_message(est, 47.7)
