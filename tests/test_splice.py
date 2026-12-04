"""Spliced-in loss, health counters and held-out rows on a tiny fake LM (CPU)."""
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import bsf_text.bsf_train as bt
from bsf_text.bsf import BSFCodec, build_bsf
from bsf_text.bsf_train import valid_mask
from bsf_text.eval_recon import (Health, ResidStats, boot_delta_ce, ce_rows, csv_rows,
                                 raw_self_check, run_eval, run_replaced, splice_metrics, CSV_COLS)
from bsf_text.evaltext import (harvest_tokens, heldout_rows, iter_acts, min_skip_rows,
                               resolve_skip_rows)
from bsf_text.featurizers import BSFFeaturizer, RawFeaturizer

D, V, NL = 8, 30, 3
BOS, PAD = 2, 0


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(D, D)

    def forward(self, x):
        return (x + torch.tanh(self.lin(x)), None)              # tuple, like HF decoder layers


class _LM(torch.nn.Module):
    """Embedding, 3 residual blocks, lm_head. Returns an object with .logits."""

    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(layers=torch.nn.ModuleList(_Block() for _ in range(NL)))
        self._blocks = self.model.layers
        self.emb = torch.nn.Embedding(V, D)
        self.lm_head = torch.nn.Linear(D, V, bias=False)

    def forward(self, ids, use_cache=False, replace=None):
        h = self.emb(ids)
        for i, b in enumerate(self.model.layers):
            h = b(h)[0]
            if replace is not None and replace[0] == i:
                h = replace[1](h)
        return SimpleNamespace(logits=self.lm_head(h))


class _Tok:
    bos_token_id, eos_token_id, pad_token_id = BOS, 1, PAD

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [3 + (ord(c) % (V - 3)) for c in text]}


def _setup(seed=0, B=4, T=12):
    torch.manual_seed(seed)
    lm = _LM().eval()
    ids = torch.randint(3, V, (B, T))
    ids[:, 0] = BOS
    return lm, ids, valid_mask(ids, BOS, PAD)


def test_identity_splice_leaves_loss_unchanged():
    lm, ids, m = _setup()
    raw = RawFeaturizer(D)
    with torch.no_grad():
        clean = run_replaced(lm, ids, 0, None, m)
        for layer in range(NL):
            assert torch.equal(run_replaced(lm, ids, layer, raw.reconstruct, m), clean)
    assert all(not b._forward_hooks for b in lm.model.layers)   # hooks removed
    a, _ = ce_rows(clean, ids, m)
    b, _ = ce_rows(run_replaced(lm, ids, 1, raw.reconstruct, m), ids, m)
    assert torch.equal(a, b)


def test_bos_position_never_replaced():
    lm, ids, m = _setup()
    ids[1, 5] = BOS                                             # a BOS inside a row is kept too
    m = valid_mask(ids, BOS, PAD)
    seen = {}

    def grab(mod, args):                                        # what layer 2 receives
        seen["h"] = args[0].clone()
    pre = lm.model.layers[2].register_forward_pre_hook(grab)
    with torch.no_grad():
        clean = run_replaced(lm, ids, 0, None, m)
        h_clean = seen["h"]
        out = run_replaced(lm, ids, 1, lambda x: torch.zeros_like(x), m)
        h_zero = seen["h"]
    pre.remove()
    assert torch.equal(h_zero[:, 0], h_clean[:, 0]) and torch.equal(h_zero[1, 5], h_clean[1, 5])
    assert (h_zero[m] == 0).all() and (h_zero[~m] != 0).any() and (h_clean[m] != 0).any()
    assert not torch.equal(out[:, 1:], clean[:, 1:])            # later positions do change


def test_zero_and_mean_ablation_hand_computed():
    lm, ids, m = _setup()
    mean = torch.randn(D)

    def manual(layer, value):
        def rep(h):
            h = h.clone()
            h[m] = value
            return h
        return lm(ids, replace=(layer, rep)).logits
    with torch.no_grad():
        for layer in range(NL):
            z = run_replaced(lm, ids, layer, lambda x: torch.zeros_like(x), m)
            assert torch.allclose(z, manual(layer, 0.0), atol=1e-6)
            mm = run_replaced(lm, ids, layer, lambda x: mean.expand_as(x), m)
            assert torch.allclose(mm, manual(layer, mean), atol=1e-6)
        # replacing the last layer with a constant makes every valid position predict the same
        z = run_replaced(lm, ids, NL - 1, lambda x: torch.zeros_like(x), m)
    assert z[m].abs().max() == 0


def test_splice_metrics_formulae():
    r = splice_metrics(2.0, 2.5, 6.0, 4.0)
    assert r["delta_ce"] == pytest.approx(0.5)
    assert r["flr_zero"] == pytest.approx(0.875) and r["flr_mean"] == pytest.approx(0.75)
    r = splice_metrics(2.0, 2.0, 6.0, 4.0)
    assert r == {"delta_ce": 0.0, "flr_zero": 1.0, "flr_mean": 1.0}
    assert splice_metrics(2.0, 6.0, 6.0, 4.0)["flr_zero"] == 0.0


def test_ce_rows_matches_cross_entropy():
    lm, ids, m = _setup(B=5, T=14)
    ids[2, 6] = BOS
    ids[3, -1] = PAD
    m = valid_mask(ids, BOS, PAD)
    with torch.no_grad():
        logits = run_replaced(lm, ids, 0, None, m)
    sums, cnt = ce_rows(logits, ids, m)
    keep = m[:, 1:-1] & m[:, 2:]
    assert cnt.sum() == keep.sum() and cnt[0] == ids.shape[1] - 2
    assert cnt[2] == ids.shape[1] - 4 and cnt[3] == ids.shape[1] - 3
    want = F.cross_entropy(logits[:, 1:-1][keep], ids[:, 2:][keep])
    assert (sums.sum() / cnt.sum()).item() == pytest.approx(want.item(), rel=1e-6)
    lo, hi = boot_delta_ce(sums + 0.3 * cnt, sums, cnt, B=200)
    assert lo == pytest.approx(0.3) and hi == pytest.approx(0.3)


def _perfect():
    """G*S = d, l0 = G, orthonormal atoms, W_enc = W_dec^T: reconstructs exactly."""
    torch.manual_seed(0)
    model, _ = build_bsf("vanilla", D, 4, 2, 4)
    Q = torch.linalg.qr(torch.randn(D, D))[0]
    with torch.no_grad():
        model.W_dec.copy_(Q)
        model.W_enc.copy_(Q.t())
    return BSFFeaturizer(BSFCodec(model, torch.randn(D), 0.7, "vanilla", device="cpu"), "perfect")


def _random_bsf():
    torch.manual_seed(1)
    model, _ = build_bsf("vanilla", D, 12, 2, 2)
    return BSFFeaturizer(BSFCodec(model, torch.zeros(D), 1.0, "vanilla", device="cpu"), "random")


def _trained_lm(B=16, T=20):
    """The fake LM trained for a moment on 'next token = token + 1', so that the clean
    loss is far below the ablated ones (an untrained LM is at chance either way)."""
    torch.manual_seed(0)
    lm = _LM()
    start = torch.randint(3, V, (B, 1))
    ids = 3 + (start - 3 + torch.arange(T)) % (V - 3)
    ids[:, 0] = BOS
    opt = torch.optim.Adam(lm.parameters(), lr=2e-2)
    for _ in range(150):
        loss = F.cross_entropy(lm(ids).logits[:, 1:-1].reshape(-1, V), ids[:, 2:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return lm.eval().requires_grad_(False), ids


def test_perfect_featurizer_flr_one_bad_featurizer_lower():
    lm, ids = _trained_lm()
    gemma = SimpleNamespace(model=lm, tok=_Tok(), device="cpu")
    rows = list(ids)
    res, per_row = run_eval(gemma, rows, 16, [1], lambda l: [RawFeaturizer(D), _perfect(), _random_bsf()],
                            batch_rows=4, chunk=64, boot=200, log=lambda s: None)
    L = res["layers"]["1"]
    f = L["featurizers"]
    assert L["ce_zero"] > res["ce_clean"] and L["ce_mean"] > res["ce_clean"]
    assert f["raw"]["delta_ce"] == 0.0 and f["raw"]["flr_zero"] == 1.0 and f["raw"]["nmse"] == 0.0
    assert abs(f["perfect"]["flr_zero"] - 1) < 1e-3 and abs(f["perfect"]["flr_mean"] - 1) < 1e-3
    assert f["perfect"]["nmse"] < 1e-8 and abs(f["perfect"]["delta_ce"]) < 1e-4
    assert f["random"]["delta_ce"] > 0 and f["random"]["nmse"] > 0.05
    assert f["random"]["flr_mean"] < f["perfect"]["flr_mean"]
    lo, hi = f["random"]["delta_ce_ci"]
    assert lo <= f["random"]["delta_ce"] <= hi
    assert f["random"]["l0_units"] == pytest.approx(2.0) and f["perfect"]["l0_units"] == pytest.approx(4.0)
    assert set(per_row[1]) == {"clean", "count", "zero", "mean", "raw", "perfect", "random"}
    assert per_row[1]["random"].shape == (16,)
    assert L["n_health_tokens"] == 16 * 19 == f["raw"]["n_tokens"]
    rows_csv = csv_rows(res)
    assert len(rows_csv) == 3 and set(rows_csv[0]) == set(CSV_COLS)


def test_health_counts():
    h = Health(n_units=5, d=3, device="cpu", checkpoints=(2, 4, 100))
    z = torch.zeros(6, 5, 2)
    z[0, 0] = torch.tensor([1.0, 0.0])                           # token 0: unit 0, one coordinate
    z[1, 1] = torch.tensor([1.0, -2.0])                          # token 1: unit 1
    z[2, 0] = torch.tensor([0.5, 0.5])
    z[3, 2] = torch.tensor([0.0, 3.0])                           # token 3: unit 2
    z[5, 3] = torch.tensor([1.0, 1.0])                           # token 5: unit 3; unit 4 never fires
    x = torch.randn(6, 3)
    h.update(x[:3], z[:3], x[:3])                                # two chunks: 3 + 3 tokens
    h.update(x[3:], z[3:], x[3:] + 1.0)
    st = ResidStats(3)
    st.update(x[:3])
    st.update(x[3:])
    assert torch.allclose(st.mean, x.mean(0), atol=1e-6) and st.n == 6
    assert st.ss_tot == pytest.approx(float((x - x.mean(0)).pow(2).sum()), rel=1e-5)
    r = h.result(st.ss_tot)
    assert r["n_tokens"] == 6 and r["l0_units"] == pytest.approx(5 / 6)
    assert r["l0_coords"] == pytest.approx(8 / 6)
    assert r["dead_frac"] == pytest.approx(1 / 5)
    assert r["dead_curve"] == [{"tokens": 2, "dead_frac": pytest.approx(3 / 5)},
                               {"tokens": 4, "dead_frac": pytest.approx(2 / 5)},
                               {"tokens": 6, "dead_frac": pytest.approx(1 / 5)}]
    fr = [c["dead_frac"] for c in r["dead_curve"]]
    assert all(a >= b for a, b in zip(fr, fr[1:]))               # monotone non-increasing
    assert r["nmse"] == pytest.approx(9.0 / st.ss_tot) and r["fve"] == pytest.approx(1 - 9.0 / st.ss_tot)
    assert r["freq_quantiles"]["q50"] == pytest.approx(1 / 6)
    raw = RawFeaturizer(3)
    hr = Health(3, 3, sparse=False)
    hr.update(x, raw.encode(x), raw.reconstruct(x))
    assert hr.result(st.ss_tot)["nmse"] == 0.0 and hr.result(st.ss_tot)["l0_units"] == 3.0


def _tcfg(**kw):
    base = dict(dataset="synthetic/generic-text", dataset_config=None, ctx=1024,
                buffer_tokens=2_000_000, eval_tokens=65_536, seqs_per_forward=8)
    base.update(kw)
    return SimpleNamespace(**base)


def test_min_skip_rows():
    t, quiet = _tcfg(), lambda s: None
    # an old run: no record of the rows it read -> token budget + 64 shuffle buffers, with a warning
    m200 = {"run_name": "old_run", "train_data": {"tokens_per_layer": 200_000_000, "ctx": 1024}}
    said, est = [], []
    assert min_skip_rows([m200], t, warn=said.append, estimated=est) == 320_690 + 16 == 320_706
    assert len(said) == 1 and "old_run" in said[0] and "--skip-rows" in said[0] and est == ["old_run"]
    assert min_skip_rows([m200], t, margin_buffers=8, warn=quiet) == 211_208 + 16   # the earlier default
    assert min_skip_rows([m200], t, margin_buffers=1, warn=quiet) == 197_523 + 16   # one buffer: too few
    m50 = {"train_data": {"tokens_per_layer": 50_000_000, "ctx": 1024}}
    assert min_skip_rows([m50, m200, m50], t, warn=quiet) == 320_706   # the largest run decides
    assert min_skip_rows([m50], t, warn=quiet) < 320_706 and min_skip_rows([], t) == 0
    # a recorded run: exactly what it read (held-out slice + training rows), no warning
    rec = {"run_name": "new", "train_data": {"tokens_per_layer": 50_000_000, "ctx": 1024},
           "layers": {23: {"rows_consumed": 60_000, "eval_rows": 65},
                      30: {"rows_consumed": 70_000, "eval_rows": 65}}}
    said, est = [], []
    assert min_skip_rows([rec], t, warn=said.append, estimated=est) == 70_000 + 65 + 16
    assert not said and est == []
    assert min_skip_rows([rec, m200], t, warn=quiet) == 320_706
    part = {"run_name": "part", "train_data": {"tokens_per_layer": 1000, "ctx": 1024},
            "layers": {23: {"rows_consumed": 90_000}, 30: {"dir": "nowhere"}}}
    said = []                    # one layer has no record: the larger of the two rules, and a warning
    assert min_skip_rows([part], t, margin_buffers=1, warn=said.append) == 90_000 + 65 + 16
    assert min_skip_rows([part], t, warn=said.append) == 125_188 + 16 and len(said) == 2
    # rows of another length: the same number of tokens is skipped
    half = min_skip_rows([m200], t, ctx=512, warn=quiet)
    assert half * 511 >= 320_706 * 1023 > (half - 1) * 511
    # what the scripts write into their results
    cfg = SimpleNamespace(bsf=SimpleNamespace(train=t), eval=SimpleNamespace(
        text=SimpleNamespace(skip_rows="auto", resume_margin_buffers=1)))
    exact = {"skip_rows": 70_081, "skip_rows_estimated": False, "skip_rows_estimated_for": []}
    assert resolve_skip_rows(None, [rec], cfg, 1024) == exact
    by_hand = resolve_skip_rows("123", [rec, m200], cfg, 1024)         # --skip-rows INT overrides
    assert by_hand == {"skip_rows": 123, "skip_rows_estimated": False, "skip_rows_estimated_for": []}
    cfg.eval.text.skip_rows = 5
    assert resolve_skip_rows(None, [rec], cfg, 1024)["skip_rows"] == 5
    assert resolve_skip_rows("auto", [rec], cfg, 1024) == exact
    mixed = resolve_skip_rows("auto", [rec, m200, part], cfg, 1024)    # margin 1 from the config
    assert mixed == {"skip_rows": 197_539, "skip_rows_estimated": True,
                     "skip_rows_estimated_for": ["old_run", "part"]}
    del cfg.eval.text.resume_margin_buffers                            # no key: the default, 64
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("builtins.print", lambda *a, **k: None)
        assert resolve_skip_rows("auto", [m200], cfg, 1024)["skip_rows"] == 320_706


@pytest.mark.parametrize("resumes", [0, 1, 3])
def test_heldout_starts_after_resumed_training(tmp_path, monkeypatch, resumes):
    """Every resume refills the shuffle buffer from fresh rows, so an interrupted run reads
    further into the stream. Held-out text must start after the last row it pulled."""
    from test_bsf_train import _Fake, _Tok as _TrainTok, _e2e_cfg, _fake_texts
    from bsf_text.bsf import load_manifest
    monkeypatch.setattr(bt, "text_stream", _fake_texts)
    orig, pulled = bt.packed_rows, {"n": 0}

    def counting(tok, texts, ctx):
        for i, r in enumerate(orig(tok, texts, ctx)):
            pulled["n"] = max(pulled["n"], i + 1)
            yield r
    monkeypatch.setattr(bt, "packed_rows", counting)
    torch.manual_seed(0)
    model = _Fake(d=8, n=4)
    model.emb = torch.nn.Embedding(50, 8)
    gemma = SimpleNamespace(model=model, tok=_TrainTok(), device="cpu")
    cfg, t = _e2e_cfg(tmp_path)
    t.ckpt_every, t.buffer_tokens = 10 ** 9, 512                  # a buffer of 34 rows
    run_dir, mpath = tmp_path / "bsf" / "run", tmp_path / "results" / "m.json"
    tokens, steps = 32 * 40, 40
    for _ in range(resumes):                                          # interrupted ...
        bt.train_group(gemma, [1, 2], cfg, t, run_dir, "run", tokens, mpath,
                       max_steps=steps // (resumes + 1))
    bt.train_group(gemma, [1, 2], cfg, t, run_dir, "run", tokens, mpath)   # ... and finished
    used = pulled["n"]                                                # rows the trainer pulled
    m = load_manifest(mpath, [1, 2])
    ev = json.loads((run_dir / "layer_01" / "eval.json").read_text())
    for l in (1, 2):
        assert m["layers"][l]["rows_consumed"] == ev["rows_consumed"]
        assert m["layers"][l]["rows_consumed"] + m["layers"][l]["eval_rows"] == used   # exact count
    said = []
    skip = min_skip_rows([m], t, warn=said.append)
    assert skip >= used and not said
    monkeypatch.setattr(bt, "packed_rows", orig)
    stream = orig(gemma.tok, _fake_texts(t), 16)
    all_rows = [next(stream) for _ in range(skip + 5)]
    held = heldout_rows(gemma.tok, t, n_tokens=5 * 15, skip_rows=skip, cache_dir=False)
    assert len(held) == 5 and all(torch.equal(a, b) for a, b in zip(held, all_rows[skip:]))
    # the budget alone (what one buffer of slack gives) is NOT enough once a run was resumed
    old = {"run_name": "run", "train_data": m["train_data"]}
    if resumes:
        assert min_skip_rows([old], t, margin_buffers=1, warn=lambda s: None) < used
    # a run without the record (manifest entry and eval.json): the default margin, with a warning
    for l in (1, 2):
        for k in ("rows_consumed", "eval_rows"):
            m["layers"][l].pop(k)
        e = run_dir / f"layer_{l:02d}" / "eval.json"
        d = json.loads(e.read_text())
        entry_only = min_skip_rows([{"layers": {l: {"_abs_dir": str(e.parent)}}, "train_data": m["train_data"]}], t)
        assert entry_only >= used                                     # eval.json alone is enough
        d.pop("rows_consumed")
        e.write_text(json.dumps(d))
    said = []
    assert min_skip_rows([m], t, warn=said.append) >= used and len(said) == 1 and "'run'" in said[0]


def _texts(_tcfg):
    import random
    rng = random.Random(0)
    while True:
        yield "".join(rng.choice("abcdefghij klmnop") for _ in range(rng.randint(5, 40)))


def test_heldout_rows_skip_and_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(bt, "text_stream", _texts)
    tok, t = _Tok(), _tcfg(ctx=16)
    stream = bt.packed_rows(tok, _texts(t), 16)
    first = [next(stream) for _ in range(12)]
    rows = heldout_rows(tok, t, n_tokens=4 * 15 - 3, skip_rows=7, cache_dir=tmp_path)
    assert len(rows) == 4 and all(torch.equal(a, b) for a, b in zip(rows, first[7:11]))
    assert all(r[0] == BOS and len(r) == 16 for r in rows)
    assert len(list(tmp_path.glob("heldout_rows_*.pt"))) == 1
    monkeypatch.setattr(bt, "text_stream", lambda t: (_ for _ in ()).throw(AssertionError("no stream")))
    again = heldout_rows(tok, t, n_tokens=4 * 15 - 3, skip_rows=7, cache_dir=tmp_path)   # from cache
    assert all(torch.equal(a, b) for a, b in zip(rows, again))
    with pytest.raises(AssertionError):                           # evaluation corpora stay refused
        monkeypatch.undo()
        heldout_rows(tok, _tcfg(ctx=16, dataset="mandarjoshi/trivia_qa"), 30, 0, cache_dir=False)


def test_iter_acts_and_harvest_tokens():
    lm, ids, m = _setup(B=6, T=10)
    ids[4, 3] = BOS
    gemma = SimpleNamespace(model=lm, tok=_Tok(), device="cpu")
    rows = list(ids)
    with torch.no_grad():
        got = list(iter_acts(gemma, rows, [0, 2], batch_rows=4))
        acts, toks, flat = harvest_tokens(gemma, rows, 2, n_tokens=40, dtype=torch.float32, batch_rows=4)
        h = lm.emb(ids)
        for b in lm.model.layers:
            h = b(h)[0]
    assert [g[0].shape[0] for g in got] == [4, 2] and set(got[0][2]) == {0, 2}
    mask = valid_mask(ids, BOS, PAD)
    assert torch.allclose(torch.cat([g[2][2] for g in got]), h[mask], atol=1e-6)
    assert acts.shape == (40, D) and torch.allclose(acts, h[mask][:40], atol=1e-6)
    assert torch.equal(toks, ids[mask][:40])
    assert torch.equal(ids.flatten()[flat], toks)                 # flat index = row * ctx + position
    assert (flat % 10 != 0).all()                                 # never position 0


class _OffByOne(RawFeaturizer):
    """A 'raw' featurizer that is not the identity."""

    def decode(self, z):
        return z.squeeze(-1) * 1.001


def test_raw_self_check_runs_first_and_checks_both_ratios():
    lm, ids = _trained_lm()
    gemma = SimpleNamespace(model=lm, tok=_Tok(), device="cpu")
    assert raw_self_check(gemma, ids[:4], 1) == 0.0                # the identity: exactly 0 on CPU
    # a broken hook is caught on the first batch, before any featurizer is loaded
    import bsf_text.eval_recon as er
    real, loaded = er.run_replaced, []
    try:                                                           # a hook that scales what it splices
        er.run_replaced = lambda model, ids, layer, fn, mask: real(
            model, ids, layer, None if fn is None else (lambda h: h * 1.01), mask)
        with pytest.raises(AssertionError, match="raw self-check failed at layer 1"):
            run_eval(gemma, list(ids), 16, [1, 2], lambda l: loaded.append(l) or [], batch_rows=4,
                     log=lambda s: None)
        assert loaded == []                                        # nothing long was started
        with pytest.raises(AssertionError):
            raw_self_check(gemma, ids[:4], 0)
        assert raw_self_check(gemma, ids[:4], 0, tol=10.0) > 0     # the tolerance is a parameter
    finally:
        er.run_replaced = real
    # a listed raw featurizer that is not the identity fails the all-rows check: both ratios
    with pytest.raises(AssertionError, match=r"FLR\(zero\).*FLR\(mean\)"):
        run_eval(gemma, list(ids), 16, [1], lambda l: [_OffByOne(D)], batch_rows=4, log=lambda s: None)
    res, _ = run_eval(gemma, list(ids), 16, [1], lambda l: [RawFeaturizer(D)], batch_rows=4,
                      log=lambda s: None)
    assert res["raw_self_check"] == {"max_abs_delta_ce": 0.0, "tol": 1e-6}


def test_heldout_cache_is_shared_across_row_counts(tmp_path, monkeypatch):
    """Scripts 10, 11 and 12 ask for different numbers of rows after the SAME skip. The
    cache is keyed by the skip, not the count: a shorter request reads the first rows of
    the file without touching the stream, a longer one extends the file."""
    calls = []
    monkeypatch.setattr(bt, "text_stream", lambda t: (calls.append(1), _texts(t))[1])
    tok, t = _Tok(), _tcfg(ctx=16)
    ref = bt.packed_rows(tok, _texts(t), 16)
    first = [next(ref) for _ in range(30)]
    big = heldout_rows(tok, t, n_tokens=10 * 15, skip_rows=5, cache_dir=tmp_path)
    assert len(big) == 10 and len(calls) == 1
    small = heldout_rows(tok, t, n_tokens=3 * 15, skip_rows=5, cache_dir=tmp_path)
    assert len(small) == 3 and len(calls) == 1                    # no second pass over the stream
    assert all(torch.equal(a, b) for a, b in zip(small, first[5:8]))
    more = heldout_rows(tok, t, n_tokens=14 * 15, skip_rows=5, cache_dir=tmp_path)
    assert len(more) == 14 and len(calls) == 2                    # extended once
    assert all(torch.equal(a, b) for a, b in zip(more, first[5:19]))
    assert len(heldout_rows(tok, t, 10 * 15, 5, cache_dir=tmp_path)) == 10 and len(calls) == 2
    assert len(list(tmp_path.glob("heldout_rows_*.pt"))) == 1
    other = heldout_rows(tok, t, 3 * 15, 6, cache_dir=tmp_path)   # another skip: another file
    assert len(calls) == 3 and torch.equal(other[0], first[6])
    assert len(list(tmp_path.glob("heldout_rows_*.pt"))) == 2


def test_dead_curve_has_no_duplicate_last_point():
    z = torch.ones(8, 3, 1)
    for n_cp, want in (((4, 8), [4, 8]), ((4,), [4, 8]), ((16,), [8])):
        h = Health(3, 2, True, "cpu", n_cp)
        h.update(torch.zeros(8, 2), z, torch.zeros(8, 2))
        assert [c["tokens"] for c in h.result(1.0)["dead_curve"]] == want
