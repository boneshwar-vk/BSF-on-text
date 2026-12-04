"""CPU-only checks of the streaming trainer's pieces (no Gemma, no FineWeb)."""
from types import SimpleNamespace

import pytest
import torch

from bsf_text.bsf_train import (resolve_layers, assert_generic_dataset, valid_mask,
                                    harvest, ShuffleBuffer, norm_stats, LayerTrainer, evaluate)


def test_layer_presets():
    assert resolve_layers("all") == list(range(42))
    assert resolve_layers("paper") == list(range(23, 36))
    assert resolve_layers("smoke") == [23, 30, 35]
    sp = resolve_layers("stride4+paper")
    assert set(range(23, 36)) <= set(sp) and {0, 4, 40} <= set(sp) and len(sp) == 21
    assert resolve_layers("original_zone", original_zone=[8, 38]) == list(range(8, 39))
    assert resolve_layers("23-25, 40") == [23, 24, 25, 40]
    assert resolve_layers([5, 3, 3]) == [3, 5]
    with pytest.raises(ValueError):
        resolve_layers("40-45")
    with pytest.raises(FileNotFoundError):
        resolve_layers("original_zone")


@pytest.mark.parametrize("name", ["pminervini/HaluEval", "halu_eval", "mandarjoshi/trivia_qa",
                                  "TriviaQA", "trivia-qa", "truthful_qa"])
def test_eval_corpora_refused(name):
    with pytest.raises(AssertionError):
        assert_generic_dataset(name)


def test_generic_corpora_allowed():
    assert_generic_dataset("HuggingFaceFW/fineweb", "sample-10BT", None)
    assert_generic_dataset("monology/pile-uncopyrighted")


def test_valid_mask_drops_bos_and_pad():
    ids = torch.tensor([[2, 5, 6, 0], [2, 7, 2, 8]])
    m = valid_mask(ids, bos_id=2, pad_id=0)
    assert m.tolist() == [[False, True, True, False], [False, True, False, True]]


class _Block(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = torch.nn.Linear(d, d)

    def forward(self, x):
        return (self.lin(x),)                       # tuple, like HF decoder layers


class _Fake(torch.nn.Module):
    def __init__(self, d=4, n=5):
        super().__init__()
        self.model = SimpleNamespace(layers=torch.nn.ModuleList(_Block(d) for _ in range(n)))
        self._layers = self.model.layers
        self.emb = torch.nn.Embedding(10, d)
        self.calls = []

    def forward(self, ids, use_cache=False):
        h = self.emb(ids)
        for i, b in enumerate(self.model.layers):
            self.calls.append(i)
            h = b(h)[0]
        return h


def test_harvest_hooks_and_stops_early():
    torch.manual_seed(0)
    m = _Fake()
    ids = torch.tensor([[1, 2, 3]])
    out = harvest(m, ids, [1, 3])
    assert set(out) == {1, 3} and out[1].shape == (1, 3, 4)
    assert m.calls == [0, 1, 2, 3]                 # layer 4 never ran
    m.calls.clear()
    h = m.emb(ids)
    for b in list(m.model.layers)[:2]:
        h = b(h)[0]
    assert torch.allclose(out[1], h)                # raw block output, layer 1
    assert not m.model.layers[0]._forward_hooks     # hooks removed


def test_shuffle_buffer_serves_each_token_once():
    d = 2
    buf = ShuffleBuffer(capacity=64, d=d, dtype=torch.float32, seed=0)
    nxt = 0
    seen = []
    for _ in range(40):
        while buf.wants() > 0:
            x = torch.arange(nxt, nxt + 7, dtype=torch.float32)[:, None].repeat(1, d)
            nxt += 7
            buf.add(x)
        seen.extend(buf.batch(8)[:, 0].long().tolist())
    assert len(seen) == len(set(seen)) == 320        # no token served twice
    assert seen != sorted(seen)                      # shuffled


def test_norm_stats_gives_unit_rms():
    x = torch.randn(20000, 32) * 7 + 3
    mu, s = norm_stats(x, chunk=3000)
    xn = (x - mu) * s
    assert torch.allclose(mu, x.mean(0), atol=1e-4)
    assert xn.pow(2).sum(1).mean().item() == pytest.approx(32, rel=1e-3)


def _cfgs(variant="vanilla"):
    b = SimpleNamespace(variant=variant, n_groups=16, group_size=2, l0=3,
                        group_lasso=SimpleNamespace(bandwidth=0.25, kernel="gaussian"))
    t = SimpleNamespace(lr=3e-3, warmup=0.05, snr=0.0, dead_window_tokens=10_000)
    return b, t


@pytest.mark.parametrize("variant", ["vanilla", "group_lasso", "grassmannian"])
def test_layer_trainer_learns_and_checkpoints(tmp_path, variant):
    torch.manual_seed(0)
    d = 12
    frames = torch.linalg.qr(torch.randn(6, d, 2))[0]
    idx = torch.randint(0, 6, (4096, 2))
    x = torch.einsum("nkc,nkdc->nd", torch.randn(4096, 2, 2), frames[idx]) * 4 + 1.5
    b, t = _cfgs(variant)
    tr = LayerTrainer(5, b, t, d, total_steps=60, device="cpu")
    mu, s = norm_stats(x)
    tr.set_norm(mu, s)
    ev0 = evaluate(tr.model, tr.mu, tr.scale, x[:1024], "cpu", 512)
    for i in range(60):
        tr.train_step(x[(i * 256) % 4096:(i * 256) % 4096 + 256])
    ev1 = evaluate(tr.model, tr.mu, tr.scale, x[:1024], "cpu", 512)
    assert ev1["nmse"] < ev0["nmse"]
    if variant != "group_lasso":
        assert ev1["l0_blocks"] == pytest.approx(3.0)
    assert 0.0 <= tr.dead_frac() <= 1.0
    tr.save_ckpt(tmp_path / "ckpt.pt", {"rows_consumed": 11})
    tr2 = LayerTrainer(5, b, t, d, total_steps=60, device="cpu")
    st = tr2.load_ckpt(tmp_path / "ckpt.pt")
    assert st["rows_consumed"] == 11 and tr2.step == 60 and tr2.tokens == tr.tokens
    for k, v in tr.model.state_dict().items():
        assert torch.equal(v, tr2.model.state_dict()[k]), k
    b2, _ = _cfgs(variant)
    b2.n_groups = 32
    with pytest.raises(RuntimeError):
        LayerTrainer(5, b2, t, d, total_steps=60, device="cpu").load_ckpt(tmp_path / "ckpt.pt")


# ------------------------------------------------ end-to-end on a fake Gemma
class _Tok:
    bos_token_id, eos_token_id, pad_token_id = 2, 1, 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [3 + (ord(c) % 40) for c in text]}


def _fake_texts(_tcfg):
    import random
    rng = random.Random(0)
    while True:
        yield "".join(rng.choice("abcdefghij klmnop") for _ in range(rng.randint(5, 40)))


def _e2e_cfg(tmp_path):
    cfg = SimpleNamespace(
        seed=0, model=SimpleNamespace(name="fake/gemma"),
        activations=SimpleNamespace(d_model=8),
        bsf=SimpleNamespace(variant="vanilla", n_groups=6, group_size=2, l0=2))
    t = SimpleNamespace(dataset="synthetic/generic-text", dataset_config=None, ctx=16,
                        batch_size=32, lr=3e-3, warmup=0.05, snr=0.0, seqs_per_forward=4,
                        buffer_tokens=128, buffer_dtype="float32", norm_tokens=100,
                        eval_tokens=30, eval_every=10, dead_window_tokens=1000,
                        log_every=5, ckpt_every=8, keep_ckpt=False, device="cpu")
    return cfg, t


def test_train_group_end_to_end_with_resume(tmp_path, monkeypatch):
    import json
    import bsf_text.bsf_train as bt
    from bsf_text.bsf import BSFCodec, load_manifest

    monkeypatch.setattr(bt, "text_stream", _fake_texts)
    torch.manual_seed(0)
    model = _Fake(d=8, n=4)
    model.emb = torch.nn.Embedding(50, 8)
    gemma = SimpleNamespace(model=model, tok=_Tok(), device="cpu")
    cfg, t = _e2e_cfg(tmp_path)
    run_dir, mpath = tmp_path / "bsf" / "run", tmp_path / "results" / "bsf_variants.json"
    tokens = 32 * 20                                   # 20 steps

    bt.train_group(gemma, [1, 2], cfg, t, run_dir, "run", tokens, mpath, max_steps=8)
    assert (run_dir / "layer_01" / "ckpt.pt").exists() and not mpath.exists()
    bt.train_group(gemma, [1, 2], cfg, t, run_dir, "run", tokens, mpath, resume=True)

    m = load_manifest(mpath, [1, 2])
    assert m["run_name"] == "run" and m["train_data"]["drop_bos"] is True
    for l in (1, 2):
        d = run_dir / f"layer_{l:02d}"
        assert bt.is_done(run_dir, l) and not (d / "ckpt.pt").exists()
        ev = json.loads((d / "eval.json").read_text())
        assert ev["tokens_trained"] == tokens and ev["l0_blocks"] == pytest.approx(2.0)
        log = [json.loads(x) for x in (d / "train_log.jsonl").read_text().splitlines()]
        assert log[-1]["step"] == 20 and "dead_frac" in log[-1]
        c = BSFCodec.load(m["layers"][l], device="cpu", verify=True)
        assert c.layer == l and c.encode(torch.randn(8)).shape == (6, 2)
