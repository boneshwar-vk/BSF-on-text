"""Trainer options: schedules, exact dead tracking, AuxK, checkpoints, CLI (CPU, tiny models)."""
import json
from types import SimpleNamespace

import pytest
import torch

import bsf_text.bsf_train as bt
from bsf_text.bsf import check_manifest_compatible, load_manifest, save_manifest
from bsf_text.bsf_train import (LayerTrainer, cosine_lr, make_scheduler, make_trainer, norm_stats,
                                train_opts)
from bsf_text.config import load_config
from bsf_text.train_cli import RECIPES, apply_overrides, build_parser

from test_bsf_train import _Fake, _Tok, _e2e_cfg, _fake_texts

D = 16


def _old_cfgs(variant="vanilla"):
    """The four-field tcfg the trainer was written for."""
    b = SimpleNamespace(variant=variant, n_groups=16, group_size=2, l0=3,
                        group_lasso=SimpleNamespace(bandwidth=0.25, kernel="gaussian"))
    t = SimpleNamespace(lr=3e-3, warmup=0.05, snr=0.0, dead_window_tokens=10_000)
    return b, t


def _data(n=4096, seed=0):
    """Sparse combinations of 48 directions in R^16, plus an offset."""
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(48, D, generator=g)
    A = A / A.norm(dim=1, keepdim=True)
    c = torch.randn(n, 48, generator=g) * (torch.rand(n, 48, generator=g) < 0.06)
    return c @ A * 4 + 1.5


def test_defaults_reproduce_old_trainer():
    torch.manual_seed(0)
    b, t = _old_cfgs()
    tr = LayerTrainer(5, b, t, D, total_steps=60, device="cpu")
    assert isinstance(tr.sched, torch.optim.lr_scheduler.OneCycleLR)
    assert tr.dead_track == "sampled" and tr.auxk["enabled"] is False
    x = _data()
    tr.set_norm(*norm_stats(x))
    ref_opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=3e-3)
    ref = torch.optim.lr_scheduler.OneCycleLR(ref_opt, max_lr=3e-3, total_steps=60, pct_start=0.05,
                                              anneal_strategy="cos", div_factor=25,
                                              final_div_factor=1e4)
    for i in range(60):
        assert tr.opt.param_groups[0]["lr"] == pytest.approx(ref_opt.param_groups[0]["lr"], rel=1e-12)
        info = tr.train_step(x[i * 64:(i + 1) * 64])
        assert set(info) == {"recon", "loss"}
        ref_opt.step()
        ref.step()


def test_default_step_equals_vendored_update():
    """One default train_step == model.loss + Adam + normalize_decoder, parameter for parameter."""
    b, t = _old_cfgs()
    x = _data(256)
    torch.manual_seed(0)
    tr = LayerTrainer(5, b, t, D, total_steps=60, device="cpu")
    tr.set_norm(*norm_stats(x))
    torch.manual_seed(0)
    ref = LayerTrainer(5, b, t, D, total_steps=60, device="cpu")
    xn = (x - tr.mu) * tr.scale
    for _ in range(3):
        tr.train_step(x)
        loss, _ = ref.model.loss(xn, target=xn)
        ref.opt.zero_grad()
        loss.backward()
        ref.opt.step()
        ref.sched.step()
        ref.model.normalize_decoder()
    for k, v in tr.model.state_dict().items():
        assert torch.equal(v, ref.model.state_dict()[k]), k


def test_cosine_schedule_endpoints():
    lr, end, W, T = 1e-4, 1e-5, 2000, 6103
    f = lambda s: cosine_lr(s, lr, end, W, T)
    assert f(0) == pytest.approx(5e-8)
    assert f(1999) == pytest.approx(1e-4) and f(2000) == pytest.approx(1e-4)
    assert f(T - 1) == pytest.approx(1e-5)
    seq = [f(s) for s in range(T)]
    assert max(seq) <= 1e-4 * (1 + 1e-12) and min(seq[W:]) >= 1e-5 * (1 - 1e-12)
    assert all(a <= b for a, b in zip(seq[:W], seq[1:W])) and all(a >= b for a, b in zip(seq[W:], seq[W + 1:]))
    # warm-up clipped to T // 2
    assert cosine_lr(4, lr, end, W, 10) == pytest.approx(1e-4)
    assert cosine_lr(0, lr, end, W, 10) == pytest.approx(2e-5)
    assert cosine_lr(9, lr, end, W, 10) == pytest.approx(1e-5)
    # the scheduler object applies the same numbers to the optimiser
    opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=lr)
    t = SimpleNamespace(schedule="cosine", lr_end=end, warmup_steps=W)
    sched = make_scheduler(opt, t, 10, lr)
    for s in range(10):
        assert opt.param_groups[0]["lr"] == pytest.approx(cosine_lr(s, lr, end, W, 10))
        opt.step()
        sched.step()
    with pytest.raises(ValueError):
        make_scheduler(opt, SimpleNamespace(schedule="linear"), 10, lr)


def _exact_cfgs(S=1, auxk=False, G=64, l0=2, **kw):
    b = SimpleNamespace(variant="vanilla", n_groups=G, group_size=S, l0=l0)
    t = SimpleNamespace(lr=3e-3, warmup=0.05, snr=0.0, dead_window_tokens=512, batch_size=128,
                        dead_track="exact",
                        auxk=SimpleNamespace(enabled=auxk, k=8, alpha=None, select="dead"), **kw)
    return b, t


def test_exact_tracking_matches_manual():
    torch.manual_seed(0)
    b, t = _exact_cfgs(S=2, G=24)
    x = _data()
    tr = LayerTrainer(0, b, t, D, total_steps=20, device="cpu")
    tr.set_norm(*norm_stats(x))
    want = torch.zeros(24, dtype=torch.long)
    for i in range(5):
        xb = x[i * 128:(i + 1) * 128]
        with torch.no_grad():
            fired = (tr.model.encode((xb - tr.mu) * tr.scale).norm(dim=-1) > 0).any(0)
        info = tr.train_step(xb)
        want[fired] = (i + 1) * 128
        assert torch.equal(tr.last_fire, want)
        assert set(info) == {"recon", "aux", "n_aux", "n_dead", "loss"}
        assert info["aux"] == 0.0 and info["n_aux"] == 0          # AuxK is off
    assert tr.dead_mask().dtype == torch.bool and tr.dead_mask().shape == (24,)


def _planted(S, auxk, steps=400):
    """56 of 64 blocks start dead (encoder columns x 1e-4). Returns (trainer, dead ids, cols)."""
    torch.manual_seed(0)
    b, t = _exact_cfgs(S=S, auxk=auxk)
    x = _data()
    tr = LayerTrainer(0, b, t, D, total_steps=steps, device="cpu")
    tr.set_norm(*norm_stats(x))
    dead = torch.arange(8, 64)
    cols = (dead[:, None] * S + torch.arange(S)).flatten()
    with torch.no_grad():
        tr.model.W_enc[:, cols] *= 1e-4
    n0 = tr.model.W_enc[:, cols].norm(dim=0).mean().item()
    for i in range(steps):
        tr.train_step(x[(i * 128) % 4096:(i * 128) % 4096 + 128])
    return tr, dead, tr.model.W_enc[:, cols].norm(dim=0).mean().item() / n0


def test_no_auxk_never_revives_planted_dead():
    tr, dead, growth = _planted(S=1, auxk=False)
    assert (tr.last_fire[dead] == 0).all()                     # all 56 never fired
    assert growth == 1.0                                       # and their encoders never moved
    assert tr.dead_frac() == pytest.approx(56 / 64)


def test_auxk_revives_planted_dead_s1():
    tr, dead, _ = _planted(S=1, auxk=True)
    assert int((tr.last_fire[dead] > 0).sum()) >= 30           # of 56


def test_auxk_grows_dead_encoder_s2():
    # Blocks revive more slowly than scalar latents, so only the encoder growth is asserted.
    tr, dead, growth = _planted(S=2, auxk=True)
    assert growth > 10


def test_auxk_rejects_group_lasso():
    b, t = _old_cfgs("group_lasso")
    t.auxk = SimpleNamespace(enabled=True, k=None, alpha=None, select="dead")
    with pytest.raises(ValueError):
        LayerTrainer(0, b, t, D, total_steps=20, device="cpu")
    b, t = _old_cfgs("group_lasso")
    t.dead_track = "exact"
    with pytest.raises(ValueError):
        LayerTrainer(0, b, t, D, total_steps=20, device="cpu")


def test_ckpt_resume_with_auxk_and_cosine(tmp_path):
    x = _data()
    mk = lambda **kw: _exact_cfgs(S=2, G=24, auxk=True, schedule="cosine", lr_end=1e-4,
                                  warmup_steps=5, **kw)
    torch.manual_seed(0)
    b, t = mk()
    tr = LayerTrainer(0, b, t, D, total_steps=40, device="cpu")
    tr.set_norm(*norm_stats(x))
    for i in range(12):
        tr.train_step(x[i * 128:(i + 1) * 128])
    tr.save_ckpt(tmp_path / "ckpt.pt", {"rows_consumed": 3})
    torch.manual_seed(1)                                       # a different init, overwritten by the load
    tr2 = LayerTrainer(0, b, t, D, total_steps=40, device="cpu")
    st = tr2.load_ckpt(tmp_path / "ckpt.pt")
    assert st["train_opts"] == tr.train_opts and st["train_opts"]["auxk"]["enabled"]
    for a in (tr, tr2):
        info = a.train_step(x[12 * 128:13 * 128])
    assert info["n_dead"] >= 0
    for k, v in tr.model.state_dict().items():
        assert torch.equal(v, tr2.model.state_dict()[k]), k
    assert torch.equal(tr.last_fire, tr2.last_fire)
    assert tr.opt.param_groups[0]["lr"] == tr2.opt.param_groups[0]["lr"]
    assert tr.sched.get_last_lr() == tr2.sched.get_last_lr()
    # different options refuse the file
    b_lr, t_lr = mk()
    t_lr.lr = 1e-3
    for b3, t3 in ((b_lr, t_lr), _exact_cfgs(S=2, G=24, auxk=True), _exact_cfgs(S=2, G=24, auxk=False)):
        with pytest.raises(RuntimeError, match="different options"):
            LayerTrainer(0, b3, t3, D, total_steps=40, device="cpu").load_ckpt(tmp_path / "ckpt.pt")


def test_old_ckpt_without_train_opts_loads(tmp_path):
    torch.manual_seed(0)
    b, t = _old_cfgs()
    x = _data()
    tr = LayerTrainer(0, b, t, D, total_steps=20, device="cpu")
    tr.set_norm(*norm_stats(x))
    tr.train_step(x[:128])
    st = tr.state({"rows_consumed": 1})
    del st["train_opts"]                                       # what the old trainer wrote
    torch.save(st, tmp_path / "ckpt.pt")
    tr2 = LayerTrainer(0, b, t, D, total_steps=20, device="cpu")
    assert tr2.load_ckpt(tmp_path / "ckpt.pt")["rows_consumed"] == 1 and tr2.step == 1
    b3, t3 = _old_cfgs()
    t3.auxk = SimpleNamespace(enabled=True, k=None, alpha=None, select="dead")
    with pytest.raises(RuntimeError, match="different options"):
        LayerTrainer(0, b3, t3, D, total_steps=20, device="cpu").load_ckpt(tmp_path / "ckpt.pt")


def test_train_group_e2e_auxk(tmp_path, monkeypatch):
    monkeypatch.setattr(bt, "text_stream", _fake_texts)
    torch.manual_seed(0)
    model = _Fake(d=8, n=4)
    model.emb = torch.nn.Embedding(50, 8)
    gemma = SimpleNamespace(model=model, tok=_Tok(), device="cpu")
    cfg, t = _e2e_cfg(tmp_path)
    cfg.seed = 7
    t.schedule, t.lr_end, t.warmup_steps = "cosine", 1e-4, 4
    t.dead_window_tokens = 64
    t.auxk = SimpleNamespace(enabled=True, k=None, alpha=None, select="dead")
    run_dir, mpath = tmp_path / "bsf" / "run", tmp_path / "results" / "m.json"
    tokens = 32 * 20
    bt.train_group(gemma, [1, 2], cfg, t, run_dir, "run", tokens, mpath, max_steps=8)
    bt.train_group(gemma, [1, 2], cfg, t, run_dir, "run", tokens, mpath, resume=True)
    m = load_manifest(mpath, [1, 2])
    assert m["seed"] == 7 and m["train_opts"]["auxk"]["enabled"] is True
    assert m["train_opts"]["schedule"] == "cosine" and m["train_opts"]["dead_track"] == "exact"
    for l in (1, 2):
        d = run_dir / f"layer_{l:02d}"
        ev = json.loads((d / "eval.json").read_text())
        assert ev["train_opts"] == m["train_opts"] and ev["seed"] == 7
        assert ev["rows_consumed"] > 0 and ev["dead_track"] == "exact"
        assert 0.5 < ev["xn_mean_norm_over_sqrt_d"] <= 1.0 + 1e-6
        assert "dead_frac_def" in ev and ev["tokens_trained"] == tokens
        log = [json.loads(x) for x in (d / "train_log.jsonl").read_text().splitlines()]
        assert log[-1]["step"] == 20
        assert all(k in log[-1] for k in ("aux", "n_dead", "n_aux", "elapsed_s", "recon", "lr"))
        assert log[-1]["lr"] == pytest.approx(1e-4)            # cosine end value


def test_default_e2e_log_has_elapsed(tmp_path, monkeypatch):
    monkeypatch.setattr(bt, "text_stream", _fake_texts)
    torch.manual_seed(0)
    model = _Fake(d=8, n=4)
    model.emb = torch.nn.Embedding(50, 8)
    gemma = SimpleNamespace(model=model, tok=_Tok(), device="cpu")
    cfg, t = _e2e_cfg(tmp_path)
    run_dir, mpath = tmp_path / "bsf" / "run", tmp_path / "results" / "m.json"
    bt.train_group(gemma, [1], cfg, t, run_dir, "run", 32 * 10, mpath)
    log = [json.loads(x) for x in (run_dir / "layer_01" / "train_log.jsonl").read_text().splitlines()]
    assert "elapsed_s" in log[-1] and "aux" not in log[-1]
    m = load_manifest(mpath)
    assert m["seed"] == 0 and m["train_opts"]["schedule"] == "onecycle"
    assert m["train_opts"]["auxk"]["enabled"] is False and m["train_opts"]["dead_track"] == "sampled"


def _cli(argv):
    cfg = load_config()
    a = build_parser().parse_args(argv)
    run_name, mpath = apply_overrides(cfg, a)
    return cfg, run_name, mpath


def test_cli_defaults_and_recipe():
    cfg, run_name, mpath = _cli([])
    t = cfg.bsf.train
    o = train_opts(cfg.bsf, t)
    assert (o["lr"], o["batch_size"], o["schedule"]) == (4e-4, 4096, "onecycle")
    assert o["auxk"]["enabled"] is False and o["dead_track"] == "sampled" and cfg.seed == 42
    assert run_name == "bsf_v1" and mpath.name == "bsf_variants.json"

    cfg, _, _ = _cli(["--recipe", "paper"])
    o = train_opts(cfg.bsf, cfg.bsf.train)
    assert (o["lr"], o["lr_end"], o["schedule"], o["warmup_steps"], o["batch_size"]) == \
        (1e-4, 1e-5, "cosine", 2000, 8192)
    assert RECIPES["paper"]["batch_size"] == 8192

    cfg, _, _ = _cli(["--recipe", "paper", "--batch-size", "4096"])
    o = train_opts(cfg.bsf, cfg.bsf.train)
    assert o["batch_size"] == 4096 and o["schedule"] == "cosine" and o["lr"] == 1e-4

    cfg, run_name, mpath = _cli(["--seed", "7", "--auxk", "--auxk-select", "runner_up",
                                 "--variant", "relu_topk", "--group-size", "1", "--l0", "32",
                                 "--run-name", "x", "--manifest", "results/manifests/x.json",
                                 "--eval-every", "500", "--dead-window-tokens", "1e6"])
    o = train_opts(cfg.bsf, cfg.bsf.train)
    assert cfg.seed == 7 and cfg.bsf.variant == "relu_topk" and cfg.bsf.train.eval_every == 500
    assert o["auxk"] == {"enabled": True, "k": 32, "alpha": 1 / 32, "select": "runner_up"}
    cfg, _, _ = _cli(["--auxk", "--auxk-alpha", "0.125"])     # the BSF paper's 1/l at l0 = 8
    assert train_opts(cfg.bsf, cfg.bsf.train)["auxk"]["alpha"] == 0.125
    cfg, _, _ = _cli(["--auxk"])                              # default config: S=4, l0=8
    assert train_opts(cfg.bsf, cfg.bsf.train)["auxk"]["alpha"] == 1 / 32
    assert o["dead_track"] == "exact" and o["dead_window_tokens"] == 1_000_000
    assert run_name == "x" and mpath.parts[-2:] == ("manifests", "x.json")

    cfg, run_name, mpath = _cli(["--pilot"])
    assert cfg.bsf.n_groups == 8192 and run_name == "bsf_v1_pilot"
    assert mpath.name == "bsf_variants_pilot.json"


def test_old_manifest_compatible_with_new_meta(tmp_path):
    old = {"run_name": "r", "variant": "vanilla", "n_groups": 4, "group_size": 2, "l0": 1,
           "layers": {}}
    path = tmp_path / "m.json"
    save_manifest(path, old)
    opts = train_opts(SimpleNamespace(l0=1, group_size=2), SimpleNamespace(lr=1e-3))
    meta = dict(old, seed=3, train_opts=opts)
    check_manifest_compatible(path, meta)                      # old manifest has neither key
    save_manifest(path, dict(old, seed=3, train_opts=opts))
    check_manifest_compatible(path, meta)
    with pytest.raises(RuntimeError, match="seed"):
        check_manifest_compatible(path, dict(meta, seed=4))
    with pytest.raises(RuntimeError, match="train_opts"):
        check_manifest_compatible(path, dict(meta, train_opts=dict(opts, lr=2e-3)))


def _init(layer, seed, per_layer, before=()):
    """W_dec of `layer` after the layers in `before` were constructed first (same run)."""
    b, t = _old_cfgs()
    if per_layer:
        t.seed_per_layer = True
    cfg = SimpleNamespace(seed=seed, bsf=b)
    torch.manual_seed(seed)                                        # what seed_everything does
    for other in before:
        make_trainer(other, cfg, t, D, 20, "cpu")
    return make_trainer(layer, cfg, t, D, 20, "cpu").model.W_dec.detach().clone()


def test_per_layer_seed_does_not_depend_on_other_layers():
    """A layer trained alone, after other layers, or after a resume that skipped finished
    layers must start from the same weights. Only with --seed; the default is unchanged."""
    alone = _init(30, 7, per_layer=True)
    assert torch.equal(alone, _init(30, 7, True, before=(23,)))
    assert torch.equal(alone, _init(30, 7, True, before=(23, 35)))
    assert not torch.equal(alone, _init(23, 7, True))             # layers differ from each other
    assert not torch.equal(alone, _init(30, 8, True))             # and seeds differ
    # the global RNG is left untouched by the per-layer path
    b, t = _old_cfgs()
    t.seed_per_layer = True
    torch.manual_seed(0)
    want = torch.rand(3)
    torch.manual_seed(0)
    make_trainer(5, SimpleNamespace(seed=0, bsf=b), t, D, 20, "cpu")
    assert torch.equal(torch.rand(3), want)
    # default (no --seed): the old behaviour, initialisation in construction order
    torch.manual_seed(7)
    ref = LayerTrainer(30, *_old_cfgs(), D, total_steps=20, device="cpu").model.W_dec.detach().clone()
    assert torch.equal(_init(30, 7, per_layer=False), ref)
    assert not torch.equal(_init(30, 7, False, before=(23,)), ref)


def test_seed_flag_switches_per_layer_init():
    cfg, _, _ = _cli([])
    assert train_opts(cfg.bsf, cfg.bsf.train)["init_seed"] == "global"
    assert not getattr(cfg.bsf.train, "seed_per_layer", False)
    cfg, _, _ = _cli(["--seed", "42"])
    assert cfg.bsf.train.seed_per_layer is True
    assert train_opts(cfg.bsf, cfg.bsf.train)["init_seed"] == "per_layer"
