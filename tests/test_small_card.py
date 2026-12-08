"""Evaluation on a small card: scripts 10 and 12 with --max-loaded, script 11 loading one
dictionary at a time. Each script is run for real (runpy) on a tiny fake language model
and tiny untrained dictionaries; the files must equal those of the all-at-once call."""
import json
import random
import re
import runpy
import sys
import types
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

import bsf_text.bsf_train as bt
import bsf_text.evaltext as et
import bsf_text.featurizers as ft
import bsf_text.runtime as rt
from bsf_text.block_rank import Lazy, analyse_layer
from bsf_text.bsf import BSFCodec, build_bsf, save_checkpoint, save_manifest, sha256_file
from bsf_text.eval_recon import run_eval
from bsf_text.featurizers import BSFFeaturizer, RawFeaturizer, parse_spec, spec_unit_size
from bsf_text.unit_search import MONTHS, WEEKDAYS

ROOT = Path(__file__).resolve().parents[1]
REAL_LOAD = ft.load_featurizer
D, NL, V, CTX = 16, 3, 300, 16
LAYERS = [1, 2]
WORDS = ("the a meeting was moved to we will see each other again on shop is closed every her "
         "flight leaves early morning report due next it happened in spring today he said that "
         "would call evening festival takes place she born of year contract ends at end sales "
         "were highest trial begins they city last month harvest usually starts late").split()


class Tok:
    bos_token_id, eos_token_id, pad_token_id = 2, 1, 0
    name_or_path = "fake/word-tok"

    def __init__(self):
        self.vocab = {}
        for w in WEEKDAYS + MONTHS + WORDS + [w.capitalize() for w in WORDS]:
            for s in (" " + w, w):
                self.vocab.setdefault(s, 3 + len(self.vocab))
        self.vocab["."] = 3 + len(self.vocab)
        self.n_known = 3 + len(self.vocab)
        self.inv = {i: s for s, i in self.vocab.items()}

    def __len__(self):
        return V

    def __call__(self, text, add_special_tokens=False, **kw):
        pieces = re.findall(r" ?[A-Za-z]+|[^A-Za-z ]", text)
        return {"input_ids": [self.vocab[p] if p in self.vocab else
                              self.n_known + zlib.crc32(p.encode()) % (V - self.n_known) for p in pieces]}

    def decode(self, ids, **kw):
        return "".join(self.inv.get(int(i), f"<{int(i)}>") for i in ids)


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(D, D)

    def forward(self, x):
        return (x + 0.3 * torch.tanh(self.lin(x)), None)


class LM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(layers=torch.nn.ModuleList(Block() for _ in range(NL)))
        self._b = self.model.layers
        self.emb = torch.nn.Embedding(V, D)
        self.lm_head = torch.nn.Linear(D, V, bias=False)

    def forward(self, ids, use_cache=False):
        h = self.emb(ids)
        h = h + 0.5 * torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], 1)   # depends on the past
        for b in self.model.layers:
            h = b(h)[0]
        return SimpleNamespace(logits=self.lm_head(h))


def _texts(_tcfg=None):
    rng = random.Random(0)
    tpl = ["The meeting was moved to {d}.", "We will see each other again on {d}.",
           "The festival takes place in {m}.", "She was born in {m} of that year."]
    while True:
        yield rng.choice(tpl).format(d=rng.choice(WEEKDAYS), m=rng.choice(MONTHS))


SHAPES = {"s1": ("vanilla", 24, 1, 3), "s2": ("vanilla", 12, 2, 2), "s4": ("vanilla", 6, 4, 1)}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("small_card")
    torch.manual_seed(0)
    lm = LM().eval().requires_grad_(False)
    gemma = SimpleNamespace(model=lm, tok=Tok(), device="cpu")
    conf = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    conf["activations"].update(n_layers=NL, d_model=D)
    conf["bsf"]["device"] = "cpu"
    conf["bsf"]["train"].update(device="cpu", ctx=CTX, buffer_tokens=256, eval_tokens=64,
                                seqs_per_forward=4, dataset="synthetic/generic-text", dataset_config=None)
    conf["eval"].update(layers=LAYERS, health_tokens=900, splice_tokens=240)
    conf["eval"]["text"].update(seqs_per_forward=4)
    cfg = root / "config.yaml"
    cfg.write_text(yaml.safe_dump(conf))
    man = {}
    for i, (name, (variant, G, S, l0)) in enumerate(SHAPES.items()):
        entries = {}
        for layer in LAYERS:
            torch.manual_seed(10 * i + layer)
            model, kw = build_bsf(variant, D, G, S, l0)
            d = root / "bsf" / name / f"layer_{layer:02d}"
            w = save_checkpoint(d, model, variant, kw, torch.zeros(D), 1.0, {"layer": layer})
            entries[layer] = {"dir": str(d), "weights": w.name, "sha256": sha256_file(w),
                              "rows_consumed": 20, "eval_rows": 5}
        man[name] = root / "manifests" / f"{name}.json"
        save_manifest(man[name], {"run_name": name, "variant": variant, "n_groups": G, "group_size": S,
                                  "l0": l0, "train_data": {"ctx": CTX, "tokens_per_layer": 300},
                                  "layers": entries})
    specs = ["raw:raw"] + [f"{n}:bsf:{p}" for n, p in man.items()]
    return SimpleNamespace(root=root, gemma=gemma, cfg=cfg, man=man, specs=specs)


def _run(world, monkeypatch, script, argv, spy=None):
    """Run scripts/<script> with Gemma, the preflight, the text stream and the cache
    directory replaced. `spy`, a dict, receives the largest number of dictionaries that
    were loaded and not yet freed at one time."""
    mod = types.ModuleType("bsf_text.model")
    mod.load_gemma = lambda cfg: world.gemma
    monkeypatch.setitem(sys.modules, "bsf_text.model", mod)
    monkeypatch.setattr(rt, "preflight", lambda *a, **k: 0.0)
    monkeypatch.setattr(bt, "text_stream", _texts)
    monkeypatch.setattr(et, "ARTIFACTS", world.root / "artifacts")
    if spy is not None:
        real, live = REAL_LOAD, set()
        spy.update(max=0, loads=[])

        def counting(spec, layer, *a, **k):
            f = real(spec, layer, *a, **k)
            free = f.free
            if spec.kind != "raw":                     # raw holds no weights
                live.add(id(f))
                spy["max"] = max(spy["max"], len(live))
                spy["loads"].append(spec.name)

            def freeing():
                live.discard(id(f))
                free()
            f.free = freeing
            return f
        monkeypatch.setattr(ft, "load_featurizer", counting)
    monkeypatch.setattr(sys, "argv", [script, "--config", str(world.cfg)] + [str(a) for a in argv])
    runpy.run_path(str(ROOT / "scripts" / script), run_name="__main__")


def _same_files(a: Path, b: Path, ignore=("max_loaded",)):
    """Same file names; JSON equal apart from the keys in `ignore`; csv/jsonl byte-equal;
    npz and npy arrays equal."""
    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k not in ignore}
        return [strip(v) for v in o] if isinstance(o, list) else o
    names = sorted(p.name for p in a.iterdir())
    assert names == sorted(p.name for p in b.iterdir())
    kinds = set()
    for n in names:
        pa, pb = a / n, b / n
        if n.endswith(".json"):
            assert strip(json.loads(pa.read_text())) == strip(json.loads(pb.read_text())), n
        elif n.endswith((".csv", ".jsonl")):
            assert pa.read_bytes() == pb.read_bytes(), n
        elif n.endswith(".npz"):
            za, zb = np.load(pa), np.load(pb)
            assert sorted(za.files) == sorted(zb.files), n
            for k in za.files:
                assert np.array_equal(za[k], zb[k], equal_nan=za[k].dtype.kind == "f"), (n, k)
        elif n.endswith(".npy"):
            assert np.array_equal(np.load(pa), np.load(pb)), n
        kinds.add(n.rsplit(".", 1)[1])
    return kinds


def _feats(world):
    return [a for s in world.specs for a in ("--featurizer", s)]


@pytest.mark.parametrize("n", [1, 2])
def test_script_10_max_loaded_writes_the_same_files(world, monkeypatch, tmp_path, n):
    args = _feats(world) + ["--boot", 50]
    spy_all, spy_n = {}, {}
    _run(world, monkeypatch, "10_eval_featurizers.py", args + ["--out", tmp_path / "all"], spy_all)
    _run(world, monkeypatch, "10_eval_featurizers.py",
         args + ["--out", tmp_path / "few", "--max-loaded", n], spy_n)
    assert {"json", "csv", "npz"} <= _same_files(tmp_path / "all", tmp_path / "few")
    assert spy_all["max"] == 3 and spy_n["max"] <= n            # 3 dictionaries, raw holds none
    assert sorted(spy_n["loads"]) == sorted(spy_all["loads"])    # each loaded once per layer
    doc = json.loads((tmp_path / "few" / "featurizer_eval.json").read_text())
    assert doc["config"]["max_loaded"] == n
    assert json.loads((tmp_path / "all" / "featurizer_eval.json").read_text())["config"]["max_loaded"] is None
    assert list(doc["layers"]["1"]["featurizers"]) == ["raw", "s1", "s2", "s4"]   # the order of the call


def test_script_10_reads_max_loaded_from_the_config(world, monkeypatch, tmp_path):
    conf = yaml.safe_load(world.cfg.read_text())
    conf["eval"]["max_loaded"] = 1
    cfg2 = tmp_path / "one.yaml"
    cfg2.write_text(yaml.safe_dump(conf))
    spy = {}
    monkeypatch.setattr(world, "cfg", cfg2)
    _run(world, monkeypatch, "10_eval_featurizers.py",
         _feats(world) + ["--boot", 20, "--layers", "1", "--out", tmp_path / "o"], spy)
    assert spy["max"] == 1
    assert json.loads((tmp_path / "o" / "featurizer_eval.json").read_text())["config"]["max_loaded"] == 1
    spy = {}                                                     # the flag overrides the config
    _run(world, monkeypatch, "10_eval_featurizers.py",
         _feats(world) + ["--boot", 20, "--layers", "1", "--out", tmp_path / "o3", "--max-loaded", 4], spy)
    assert spy["max"] == 3                                       # raw and the three dictionaries


@pytest.mark.parametrize("n", [1, 2])
def test_script_12_max_loaded_writes_the_same_files(world, monkeypatch, tmp_path, n):
    args = _feats(world) + ["--part", "both", "--tokens", 900, "--topk", 4, "--units", "0,1"]
    spy_all, spy_n = {}, {}
    _run(world, monkeypatch, "12_units.py", args + ["--out", tmp_path / "all"], spy_all)
    _run(world, monkeypatch, "12_units.py", args + ["--out", tmp_path / "few", "--max-loaded", n], spy_n)
    assert {"json", "csv", "npz", "jsonl", "npy"} <= _same_files(tmp_path / "all", tmp_path / "few")
    assert spy_all["max"] == 3 and spy_n["max"] <= n
    doc = json.loads((tmp_path / "few" / "known_answer.json").read_text())
    assert doc["max_loaded"] == n
    # the matched sets of the S=1 featurizer use the block sizes of every LISTED featurizer,
    # also when it is loaded alone
    for layer in ("1", "2"):
        got = doc["results"]["weekday"]["s1"][layer]
        assert sorted(got["matched"]) == ["S2", "S2x3", "S4", "S4x3"], layer
        assert "matched" not in doc["results"]["weekday"]["s2"][layer]
        assert "matched" not in doc["results"]["weekday"]["raw"][layer]


def test_script_12_matched_sizes_come_from_the_listed_featurizers(world, monkeypatch, tmp_path):
    """Only an S=1 and an S=4 featurizer listed: the matched sizes are those of S=4 alone."""
    specs = [world.specs[1], world.specs[3]]
    args = [a for s in specs for a in ("--featurizer", s)] + ["--part", "weekday", "--tokens", 600,
                                                              "--layers", "1", "--max-loaded", 1]
    _run(world, monkeypatch, "12_units.py", args + ["--out", tmp_path / "o"])
    doc = json.loads((tmp_path / "o" / "known_answer.json").read_text())
    assert sorted(doc["results"]["weekday"]["s1"]["1"]["matched"]) == ["S4", "S4x3"]
    assert spec_unit_size(parse_spec(specs[1])) == 4 and spec_unit_size(parse_spec("r:raw")) == 1


def test_script_11_loads_one_dictionary_at_a_time(world, monkeypatch, tmp_path):
    spy = {}
    args = _feats(world) + ["--tokens", 900, "--min-count", 5, "--control-from", "s1",
                            "--control-top", 16, "--out", tmp_path / "o"]
    _run(world, monkeypatch, "11_block_rank.py", args, spy)
    assert spy["max"] == 1                                       # never two listed dictionaries at once
    assert spy["loads"] == ["s2", "s4", "s1"] * 2                # blocks in turn, then the control
    doc = json.loads((tmp_path / "o" / "block_rank.json").read_text())
    assert {"s2", "untrained_s2", "s4", "untrained_s4", "random_sparse_S2", "random_dense_S4"} <= set(doc["results"])
    assert doc["results"]["s2"]["1"]["role"] == "featurizer" and doc["results"]["s2"]["1"]["unit_size"] == 2


def _loaded(world, layer):
    return {n: ft.load_featurizer(parse_spec(f"{n}:bsf:{p}"), layer, "cpu") for n, p in world.man.items()}


def test_analyse_layer_lazy_equals_loaded(world):
    """Handles that load on demand give the same statistics as featurizers loaded up front,
    and a featurizer that is neither a block featurizer nor the control is never loaded."""
    g = torch.Generator().manual_seed(0)
    acts = torch.randn(1500, D, generator=g)
    f = _loaded(world, 1)
    want_sizes, got_sizes = {}, {}
    want = analyse_layer([f["s1"], f["s2"], f["s4"]], acts, f["s1"], 16, 5, 3, sizes=want_sizes)
    loads = []

    def lazy(name):
        def load():
            loads.append(name)
            return _loaded(world, 1)[name]
        return Lazy(name, SHAPES[name][2], load)
    extra = Lazy("unused", 1, lambda: (_ for _ in ()).throw(AssertionError("must not be loaded")))
    hs = {n: lazy(n) for n in SHAPES}
    got = analyse_layer([hs["s1"], extra, hs["s2"], hs["s4"]], acts, hs["s1"], 16, 5, 3, sizes=got_sizes)
    assert list(got) == list(want) and got_sizes == want_sizes and loads == ["s2", "s4", "s1"]
    for name in want:
        for k in want[name]:
            assert torch.equal(torch.nan_to_num(want[name][k], nan=-7.0),
                               torch.nan_to_num(got[name][k], nan=-7.0)), (name, k)
    with pytest.raises(ValueError, match="unit size 1"):
        analyse_layer([hs["s2"]], acts, hs["s2"])


def test_run_eval_groups_equal_all_at_once(world):
    torch.manual_seed(0)
    ids = torch.randint(3, V, (12, CTX))
    ids[:, 0] = 2
    rows = list(ids)
    loaders = [lambda l: RawFeaturizer(D)] + [
        (lambda l, n=n: _loaded(world, l)[n]) for n in SHAPES]
    quiet = lambda s: None
    ref, ref_rows = run_eval(world.gemma, rows, 8, LAYERS, loaders, 4, chunk=64, boot=30, log=quiet)
    old, _ = run_eval(world.gemma, rows, 8, LAYERS, lambda l: [ld(l) for ld in loaders], 4, chunk=64,
                      boot=30, log=quiet)                        # the earlier calling form
    assert old == ref
    for n in (1, 2, 3, 10):
        got, got_rows = run_eval(world.gemma, rows, 8, LAYERS, loaders, 4, chunk=64, boot=30,
                                 log=quiet, max_loaded=n)
        assert got == ref, n
        for layer in LAYERS:
            assert list(got_rows[layer]) == list(ref_rows[layer])
            assert all(np.array_equal(got_rows[layer][k], ref_rows[layer][k]) for k in ref_rows[layer])
    with pytest.raises(ValueError, match="list of per-featurizer loaders"):
        run_eval(world.gemma, rows, 8, LAYERS, lambda l: [], 4, log=quiet, max_loaded=1)
    empty, _ = run_eval(world.gemma, rows, 8, [1], [], 4, log=quiet, max_loaded=2)
    assert empty["layers"]["1"]["featurizers"] == {} and empty["layers"]["1"]["ce_zero"] > 0
