"""The common featurizer interface (CPU, tiny random models, no network)."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bsf_text.bsf import (BSFCodec, build_bsf, save_checkpoint, save_manifest, sha256_file)
from bsf_text.config import REPO_ROOT
from bsf_text.featurizers import (BSFFeaturizer, FeaturizerSpec, GemmaScopeFeaturizer,
                                  RawFeaturizer, content_hash, featurizer_identity,
                                  load_featurizer, parse_spec, parse_specs, public_path,
                                  spec_layers)
from bsf_text.gemma_scope import JumpReLUSAE, load_layer, nearest_l0

D = 16


def test_parse_spec():
    assert parse_spec("raw:raw") == FeaturizerSpec("raw", "raw", None, {})
    s = parse_spec("gscope:gemmascope:variants=/data/sae_variants.json")
    assert (s.name, s.kind, s.arg, s.opts) == ("gscope", "gemmascope", None,
                                               {"variants": "/data/sae_variants.json"})
    s = parse_spec("topk:bsf:results/manifests/b_topk_s1.json")
    assert (s.kind, s.arg, s.opts) == ("bsf", "results/manifests/b_topk_s1.json", {})
    s = parse_spec("bsf4c:bsf:results/manifests/b_bsf_s4.json,space=coords")
    assert s.arg == "results/manifests/b_bsf_s4.json" and s.opts == {"space": "coords"}
    s = parse_spec("gs.2:gemmascope:dir=/models/gs,l0=40,width=width_16k")
    assert s.opts == {"dir": "/models/gs", "l0": "40", "width": "width_16k"}
    assert [x.name for x in parse_specs(["a:raw", "b:raw"])] == ["a", "b"]
    with pytest.raises(ValueError, match="duplicate"):
        parse_specs(["a:raw", "a:bsf:m.json"])
    for bad in ("raw", "my name:raw", "a/b:raw", "x:sae", "x:bsf", "x:raw:foo",
                "x:bsf:m.json,space=blocks", "x:bsf:a.json,b.json"):
        with pytest.raises(ValueError):
            parse_spec(bad)


def test_raw_is_identity():
    f = RawFeaturizer(D)
    x = torch.randn(3, 5, D) * 40
    z = f.encode(x)
    assert z.shape == (3, 5, D, 1) and torch.equal(f.decode(z), x)
    assert torch.equal(f.reconstruct(x), x)
    xb = x.to(torch.bfloat16)                                # bf16 -> fp32 -> bf16 is exact
    assert torch.equal(f.reconstruct(xb.float()).to(torch.bfloat16), xb)
    assert f.W_units.shape == (D, 1, D) and f.bias.shape == (D,)
    assert torch.equal(torch.einsum("ngs,gsd->nd", z[0], f.W_units) + f.bias, x[0])
    assert (f.n_units, f.unit_size, f.sparse, f.signed) == (D, 1, False, True)


def _manifest(tmp_path, variant, G, S, l0, seed=0, layer=5):
    torch.manual_seed(seed)
    model, kw = build_bsf(variant, D, G, S, l0)
    with torch.no_grad():
        for prm in model.parameters():
            prm.add_(0.1 * torch.randn_like(prm))
        model.normalize_decoder()
    d = tmp_path / f"{variant}_{S}" / f"layer_{layer:02d}"
    wf = save_checkpoint(d, model, variant, kw, torch.randn(D) * 2, 0.4, {"layer": layer})
    mpath = tmp_path / f"{variant}_{S}.json"
    save_manifest(mpath, {"run_name": f"{variant}_{S}", "variant": variant, "n_groups": G,
                          "group_size": S, "l0": l0,
                          "train_opts": {"auxk": {"enabled": variant == "relu_topk"}},
                          "layers": {layer: {"dir": str(d), "weights": wf.name,
                                             "sha256": sha256_file(wf)}}})
    return mpath, d


@pytest.mark.parametrize("variant,S", [("vanilla", 4), ("vanilla", 1), ("grassmannian", 3),
                                       ("relu_topk", 1)])
def test_bsf_featurizer_matches_codec(tmp_path, variant, S):
    G, l0 = 10, 3
    mpath, d = _manifest(tmp_path, variant, G, S, l0)
    spec = parse_spec(f"f:bsf:{mpath}")
    assert spec_layers(spec) == [5]
    f = load_featurizer(spec, 5, device="cpu")
    codec = BSFCodec.load_dir(d, device="cpu")
    x = torch.randn(7, D) * 3 + 1
    z = f.encode(x)
    assert z.shape == (7, G, S) and torch.equal(z, codec.encode(x))
    assert torch.equal(f.decode(z), codec.decode(z))
    assert torch.equal(f.reconstruct(x), codec.decode(codec.encode(x)))
    assert f.W_units.shape == (G, S, D) and f.bias.shape == (D,)
    assert torch.allclose(f.decode(z), torch.einsum("ngs,gsd->nd", z, f.W_units) + f.bias, atol=1e-5)
    assert (f.n_units, f.unit_size, f.layer, f.kind, f.sparse) == (G, S, 5, "bsf", True)
    assert f.signed is (variant != "relu_topk")
    assert f.describe == f"{variant} G={G} S={S} l0={l0}" + (" auxk" if variant == "relu_topk" else "")
    with pytest.raises(RuntimeError):
        load_featurizer(spec, 6, device="cpu")                 # no such layer: never substitute


def _write_gs(root, layer, width, l0, n=24, seed=0):
    rng = np.random.default_rng(seed)
    p = root / f"layer_{layer}" / width / f"average_l0_{l0}"
    p.mkdir(parents=True)
    arrs = {"W_enc": rng.normal(size=(D, n)).astype(np.float32),
            "W_dec": rng.normal(size=(n, D)).astype(np.float32),
            "b_enc": rng.normal(size=n).astype(np.float32),
            "b_dec": rng.normal(size=D).astype(np.float32),
            "threshold": rng.uniform(0.2, 1.5, size=n).astype(np.float32)}
    np.savez(p / "params.npz", **arrs)
    return {k: torch.from_numpy(v) for k, v in arrs.items()}


def test_gemma_scope_from_local_npz(tmp_path):
    w = _write_gs(tmp_path, 30, "width_131k", 28, seed=1)
    _write_gs(tmp_path, 30, "width_131k", 120, seed=2)
    assert nearest_l0([120, 28, 51], 30) == 28
    cfg = SimpleNamespace(external=SimpleNamespace(gemma_scope=SimpleNamespace(
        repo="google/gemma-scope-9b-pt-res", width="width_131k", l0_target=30, variants=None,
        local_dir=None)), activations=SimpleNamespace(d_model=D))
    f = load_featurizer(parse_spec(f"gs:gemmascope:dir={tmp_path}"), 30, device="cpu", cfg=cfg)
    assert isinstance(f, GemmaScopeFeaturizer) and f.sae.average_l0 == 28
    x = torch.randn(2, 6, D) * 2
    z = f.encode(x)
    pre = x @ w["W_enc"] + w["b_enc"]
    want = (pre > w["threshold"]) * torch.relu(pre)
    assert z.shape == (2, 6, 24, 1) and torch.equal(z[..., 0], want)
    assert (z >= 0).all() and ((z[..., 0] > 0) == (pre > w["threshold"])).all()
    assert torch.equal(f.decode(z), want @ w["W_dec"] + w["b_dec"])
    assert f.W_units.shape == (24, 1, D) and torch.equal(f.bias, w["b_dec"])
    assert (f.n_units, f.unit_size, f.sparse, f.signed) == (24, 1, True, False)
    # the variants file pins the bucket; l0= moves the target; encoder-only has no decoder
    var = tmp_path / "variants.json"
    var.write_text('{"30": 120}')
    assert load_layer(30, {"local_dir": str(tmp_path), "variants": str(var)}, "cpu").average_l0 == 120
    f2 = load_featurizer(parse_spec(f"gs:gemmascope:dir={tmp_path},l0=100"), 30, "cpu",
                         need_decoder=False, cfg=cfg)
    assert f2.sae.average_l0 == 120
    with pytest.raises(RuntimeError):
        f2.decode(f2.encode(x))
    with pytest.raises(FileNotFoundError):
        load_layer(31, {"local_dir": str(tmp_path)}, "cpu")
    sae = JumpReLUSAE.from_npz(tmp_path / "layer_30/width_131k/average_l0_28/params.npz", "cpu", False)
    assert (sae.d_model, sae.d_sae) == (D, 24)


def test_features_spaces(tmp_path):
    x = torch.randn(4, D)
    for variant, S in (("vanilla", 1), ("vanilla", 4)):
        mpath, _ = _manifest(tmp_path, variant, 10, S, 3)
        f = load_featurizer(parse_spec(f"f:bsf:{mpath}"), 5, device="cpu")
        z = f.encode(x)
        assert f.features(z, "unit_norm").shape == (4, 10)
        assert f.features(z, "coords").shape == (4, 10 * S)
        assert torch.equal(f.features(z, "unit_norm"), z.norm(dim=-1))
        assert f.default_space == "unit_norm"
        fc = load_featurizer(parse_spec(f"f:bsf:{mpath},space=coords"), 5, device="cpu")
        assert fc.default_space == "coords"
    raw = RawFeaturizer(D)
    assert raw.default_space == "coords" and raw.features(raw.encode(x), "coords").shape == (4, D)
    assert torch.equal(raw.features(raw.encode(x), "coords"), x)
    with pytest.raises(ValueError):
        raw.features(raw.encode(x), "blocks")
    cfg = SimpleNamespace(activations=SimpleNamespace(d_model=D))
    r = load_featurizer(parse_spec("r:raw"), 3, device="cpu", cfg=cfg)
    assert (r.d_model, r.layer, r.name) == (D, 3, "r") and spec_layers(parse_spec("r:raw"), 4) == [0, 1, 2, 3]


def test_public_path(tmp_path):
    assert public_path(REPO_ROOT / "results" / "manifests" / "x.json") == "results/manifests/x.json"
    assert public_path("results/eval") == "results/eval"       # relative = repo-relative
    outside = tmp_path / "somewhere" / "sae_variants.json"
    assert public_path(outside) == "sae_variants.json"
    assert str(tmp_path) not in public_path(outside)


def test_featurizer_identity_is_content_not_name(tmp_path):
    """A cache keyed on this must change when the weights change, and only then."""
    a, b = tmp_path / "a", tmp_path / "b"
    for root, seed in ((a, 1), (b, 2)):                           # same names, different weights
        _write_gs(root, 30, "width_131k", 28, seed=seed)
    ida = featurizer_identity(parse_spec(f"gs:gemmascope:dir={a}"), [30])
    idb = featurizer_identity(parse_spec(f"gs:gemmascope:dir={b}"), [30])
    assert ida != idb and ida[0] == "gemmascope" and ida[2][0] == 28
    c = tmp_path / "moved" / "elsewhere"                          # same content under another path
    c.parent.mkdir()
    a.rename(c)
    assert featurizer_identity(parse_spec(f"other_name:gemmascope:dir={c}"), [30]) == ida
    # the variants file counts by content too
    _write_gs(c, 30, "width_131k", 120, seed=3)
    v1, v2 = tmp_path / "v.json", tmp_path / "sub" / "v.json"
    v2.parent.mkdir()
    v1.write_text('{"30": 28}')
    v2.write_text('{"30": 120}')                                  # same file name, another bucket
    i1 = featurizer_identity(parse_spec(f"gs:gemmascope:dir={c},variants={v1}"), [30])
    i2 = featurizer_identity(parse_spec(f"gs:gemmascope:dir={c},variants={v2}"), [30])
    assert i1 != i2 and i1[2] == ida[2] and i2[2][0] == 120
    # a Hugging Face cache entry: a link to a blob named by its sha256 is not read again
    blob = tmp_path / ("ab" * 32)
    blob.write_bytes(b"x")
    link = tmp_path / "params.npz"
    link.symlink_to(blob)
    assert content_hash(link) == "ab" * 32 and len(content_hash(v1)) == 64
    # bsf: the weights' sha256; raw: nothing to hash
    m1, _ = _manifest(tmp_path / "r1", "vanilla", 10, 4, 3, seed=0)
    m2, _ = _manifest(tmp_path / "r2", "vanilla", 10, 4, 3, seed=1)
    assert featurizer_identity(parse_spec(f"x:bsf:{m1}"), [5]) != featurizer_identity(parse_spec(f"x:bsf:{m2}"), [5])
    assert featurizer_identity(parse_spec(f"x:bsf:{m1}"), [5]) == featurizer_identity(parse_spec(f"y:bsf:{m1}"), [5])
    assert featurizer_identity(parse_spec("r:raw"), [1, 2]) == ["raw"]


def test_preact_is_the_code_before_the_gate(tmp_path):
    """`preact` = encoder output before TopK / threshold, in the units of `encode`: equal to
    the code wherever the unit is on, defined everywhere else too."""
    import numpy as np
    from bsf_text.featurizers import Featurizer
    from bsf_text.gemma_scope import JumpReLUSAE
    torch.manual_seed(0)
    x = torch.randn(40, 12) * 2 + 0.5
    for variant, S in (("vanilla", 1), ("vanilla", 4), ("grassmannian", 3), ("relu_topk", 1)):
        model, _ = build_bsf(variant, 12, 8, S, 2)
        f = BSFFeaturizer(BSFCodec(model, torch.randn(12), 0.6, variant, device="cpu"))
        z, a = f.encode(x), f.preact(x)
        assert a.shape == z.shape == (40, 8, S)
        on = z.norm(dim=-1) > 0
        assert torch.allclose(a[on], z[on], atol=1e-5) and (a[~on].norm(dim=-1) > 0).any()
        assert f.preact(x[0]).shape == (8, S)
    rng = np.random.default_rng(0)
    sae = JumpReLUSAE(rng.normal(size=(12, 20)), rng.normal(size=20), rng.random(20) + 0.5,
                      rng.normal(size=(20, 12)), rng.normal(size=12), "cpu")
    g = GemmaScopeFeaturizer(sae)
    z, a = g.encode(x), g.preact(x)
    assert a.shape == z.shape and (a >= 0).all() and torch.equal(a[z > 0], z[z > 0])
    assert ((a > 0) & (z == 0)).any()                       # below the threshold: gated off
    r = RawFeaturizer(12)
    assert torch.equal(r.preact(x), r.encode(x))
    with pytest.raises(NotImplementedError):
        Featurizer().preact(x)
