"""CPU-only checks of the BSF adapter math. Tiny random BSFs; no GPU, no downloads."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bsf_text.bsf import (BSFCodec, build_bsf, save_checkpoint, load_manifest,
                              save_manifest, update_manifest, manifest_layers,
                              block_features, feature_dim)
from bsf_text.stage1_gpe import gpe_features, gpe_dim, resolve_zone, is_contiguous, zone_indices
from bsf_text.stage2_cdla import (cdla_scores, cdla_block_scores, block_readout,
                                      CDLAAccumulator, concentration)
from bsf_text.config import acts_dir

D, G, S, K = 16, 8, 3, 2


def tiny_codec(variant="vanilla", g=G, s=S, k=K, seed=0):
    torch.manual_seed(seed)
    model, _ = build_bsf(variant, D, g, s, k)
    with torch.no_grad():                      # a non-trivial encoder bias and decoder
        for n, prm in model.named_parameters():
            prm.add_(0.1 * torch.randn_like(prm))
        model.normalize_decoder()
    mu = torch.randn(D) * 3.0
    return BSFCodec(model, mu, scale=0.37, variant=variant, device="cpu")


def raw_x(n=5, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, D, generator=g) * 5.0 + 2.0


# ---------------------------------------------------------- encode / decode
@pytest.mark.parametrize("variant", ["vanilla", "grassmannian", "group_lasso"])
def test_raw_unit_roundtrip(variant):
    c = tiny_codec(variant)
    x = raw_x()
    z = c.encode(x)
    assert z.shape == (5, G, S) and not z.requires_grad
    xn = (x - c.mu) * c.scale
    with torch.no_grad():
        xh_n, zn = c.model(xn)
    # z_raw = z / s ; x_hat = z_raw @ W_dec + mu = model's own decode / s + mu
    assert torch.allclose(z, zn / c.scale, atol=1e-6)
    assert torch.allclose(c.decode(z), xh_n / c.scale + c.mu, atol=1e-5)
    man = torch.einsum("ngs,gsd->nd", z, c.W_dec_blocks) + c.mu
    assert torch.allclose(man, c.decode(z), atol=1e-5)


def test_encode_any_leading_shape():
    c = tiny_codec()
    x = raw_x(6)
    z_batch = c.encode(x)
    assert c.encode(x[0]).shape == (G, S)                          # 1-D, as Stage II/III call it
    assert torch.allclose(c.encode(x[0]), z_batch[0], atol=1e-6)
    assert c.encode(x.view(2, 3, D)).shape == (2, 3, G, S)
    assert torch.allclose(c.encode(x.view(2, 3, D)).view(6, G, S), z_batch, atol=1e-6)


def test_topk_block_l0_exact():
    c = tiny_codec()
    nb = c.block_norms(c.encode(raw_x(50)))
    assert nb.shape == (50, G)
    assert torch.all((nb > 0).sum(-1) == K)


def test_group_lasso_eval_no_buffer_mutation():
    c = tiny_codec("group_lasso")
    assert not c.model.training
    before = {k: v.clone() for k, v in c.model.named_buffers()}
    c.encode(raw_x(20))
    for k, v in c.model.named_buffers():
        assert torch.equal(v, before[k]), k


def test_unit_norm_atoms():
    c = tiny_codec()
    assert torch.allclose(c.W_dec_blocks.norm(dim=-1), torch.ones(G, S), atol=1e-5)


# ---------------------------------------------------------- C-DLA
def test_block_cdla_sums_to_reconstruction_contrast():
    c = tiny_codec()
    x = raw_x(4)
    dv = torch.randn(D)
    for xi in x:
        z = c.encode(xi)
        C = cdla_block_scores(z, c.W_dec_blocks, dv)
        assert C.shape == (G,)
        assert torch.allclose(C.sum(), (c.decode(z) - c.mu) @ dv, rtol=1e-5, atol=1e-5)
    # batched form broadcasts
    Z = c.encode(x)
    assert torch.allclose(cdla_block_scores(Z, c.W_dec_blocks, dv).sum(-1),
                          (c.decode(Z) - c.mu) @ dv, rtol=1e-5, atol=1e-5)


def test_block_size_one_matches_scalar_cdla():
    c = tiny_codec(s=1, k=3)
    dv = torch.randn(D)
    z = c.encode(raw_x(1)[0])                                     # [G, 1]
    C_block = cdla_block_scores(z, c.W_dec_blocks, dv)
    C_scalar = cdla_scores(z.reshape(-1), c.W_dec_blocks.reshape(G, D), dv)
    assert torch.allclose(C_block, C_scalar, atol=1e-6)


def test_block_readout_shape():
    c = tiny_codec()
    assert block_readout(c.W_dec_blocks, torch.randn(D)).shape == (G, S)


def test_top_k_pooled_indexing():
    layers = [3, 5, 7]
    acc = CDLAAccumulator(layers, 6, device="cpu")
    for l in layers:
        acc.update(l, torch.zeros(6))
    plant = {(5, 4): -9.0, (7, 0): 8.0, (3, 5): 7.0}
    for (l, g), v in plant.items():
        C = torch.zeros(6); C[g] = v
        acc.update(l, C)
    top = acc.top_k_pooled(3, block_size=4)
    assert [(t["layer"], t["block"]) for t in top] == [(5, 4), (7, 0), (3, 5)]
    assert all(t["block_size"] == 4 for t in top)
    assert top[0]["mean_abs_C"] == pytest.approx(4.5)
    assert top[0]["mean_signed_C"] == pytest.approx(-4.5)          # sign kept


def test_top_k_pooled_rejects_mixed_widths():
    acc = CDLAAccumulator([1, 2], 4, device="cpu")
    acc.sum[2] = torch.zeros(5, dtype=torch.float64)
    with pytest.raises(ValueError):
        acc.top_k_pooled(2)


def test_concentration_unit_key():
    c = concentration(np.r_[np.zeros(10), np.arange(1, 11)])
    assert c["unit"] == "block" and c["n_features"] == 10 and c["n_features_total"] == 20


# ---------------------------------------------------------- features
def test_probe_feature_widths():
    c = tiny_codec()
    z = c.encode(raw_x(7))                                        # [7, G, S]
    cols = torch.tensor([1, 4, 6])
    zb = z[:, cols]                                               # [7, 3, S]
    dirs = torch.nn.functional.normalize(torch.randn(3, S), dim=-1)
    bn = block_features(zb, "block_norm")
    co = block_features(zb, "coords")
    pr = block_features(zb, "proj", dirs)
    assert bn.shape == (7, 3 * feature_dim("block_norm", S))
    assert co.shape == (7, 3 * feature_dim("coords", S)) == (7, 3 * S)
    assert pr.shape == (7, 3 * feature_dim("proj", S))
    assert torch.allclose(pr, (zb * dirs).sum(-1))
    assert torch.allclose(bn, zb.norm(dim=-1))
    with pytest.raises(ValueError):
        block_features(zb, "proj")
    with pytest.raises(ValueError):
        feature_dim("nope", S)


def test_gpe_feature_widths():
    z = tiny_codec().encode(raw_x(2))
    assert gpe_features(z, "block_norm").shape == (2, gpe_dim("block_norm", G, S)) == (2, G)
    assert gpe_features(z, "coords").shape == (2, gpe_dim("coords", G, S)) == (2, G * S)
    with pytest.raises(ValueError):
        gpe_features(z, "x")


# ---------------------------------------------------------- manifest + checkpoints
def test_manifest_and_checkpoint_roundtrip(tmp_path):
    c = tiny_codec()
    ldir = tmp_path / "bsf" / "run" / "layer_07"
    wfile = save_checkpoint(ldir, c.model, "vanilla", {"d": D, "n_groups": G, "group_size": S, "l0": K},
                            c.mu, c.scale, {"layer": 7})
    from bsf_text.bsf import sha256_file
    entry = {"dir": str(ldir), "weights": wfile.name, "sha256": sha256_file(wfile), "nmse": 0.1}
    mpath = tmp_path / "results" / "bsf_variants.json"
    meta = {"run_name": "run", "variant": "vanilla", "n_groups": G, "group_size": S, "l0": K}
    update_manifest(mpath, meta, 7, entry)
    update_manifest(mpath, meta, 3, dict(entry))
    m = load_manifest(mpath, [3, 7])
    assert manifest_layers(m) == [3, 7] and m["run_name"] == "run"
    assert not list(mpath.parent.glob("*.tmp"))                    # atomic write left no tmp
    with pytest.raises(RuntimeError):
        load_manifest(mpath, [3, 9])                               # missing layer is fatal
    with pytest.raises(RuntimeError):
        update_manifest(mpath, dict(meta, n_groups=G + 1), 8, entry)   # mixed runs refused
    c2 = BSFCodec.load(m["layers"][7], device="cpu", verify=True)
    x = raw_x()
    assert torch.equal(c2.encode(x), c.encode(x))
    assert torch.allclose(c2.mu, c.mu) and c2.scale == pytest.approx(c.scale)
    save_manifest(mpath, m)                                        # int keys -> str keys
    assert load_manifest(mpath)["layers"][7]["nmse"] == 0.1
    bad = dict(m["layers"][7], sha256="0" * 64)
    with pytest.raises(RuntimeError):
        BSFCodec.load(bad, device="cpu", verify=True)


def test_group_lasso_checkpoint_roundtrip(tmp_path):
    c = tiny_codec("group_lasso")
    _, kw = build_bsf("group_lasso", D, G, S, K)
    save_checkpoint(tmp_path, c.model, "group_lasso", kw, c.mu, c.scale)
    c2 = BSFCodec.load_dir(tmp_path, device="cpu")
    x = raw_x()
    assert c2.variant == "group_lasso" and not c2.model.training
    assert torch.equal(c2.encode(x), c.encode(x))


# ---------------------------------------------------------- acts_dir fallback
def _cfg(tmp_path, reuse_acts=True):
    return SimpleNamespace(
        activations=SimpleNamespace(n_layers=42, d_model=3584),
        paths=SimpleNamespace(artifacts=tmp_path / "bsf_repo" / "artifacts",
                              hallusae_root=tmp_path / "hallusae"),
        reuse=SimpleNamespace(acts=reuse_acts, data=True))


def _write_npz(d, shape=(42, 1, 3584), keys=("gen_ids", "gold_ids")):
    d.mkdir(parents=True, exist_ok=True)
    extra = {k: np.zeros(1, np.int64) for k in keys}
    np.savez(d / "s0.npz", acts=np.zeros(shape, np.float16), **extra)


def test_acts_dir_fallback_order(tmp_path):
    cfg = _cfg(tmp_path)
    orig = tmp_path / "hallusae" / "artifacts" / "acts" / "halueval_x"
    _write_npz(orig)
    before = sorted(p.name for p in orig.iterdir())
    assert acts_dir(cfg, "whatever/halueval_x.jsonl") == orig     # falls back to the original
    assert sorted(p.name for p in orig.iterdir()) == before        # read-only
    own = cfg.paths.artifacts / "acts" / "halueval_x"
    _write_npz(own)
    assert acts_dir(cfg, "halueval_x.jsonl") == own                # own cache wins
    with pytest.raises(FileNotFoundError):
        acts_dir(_cfg(tmp_path, reuse_acts=False), "other.jsonl")
    _write_npz(tmp_path / "hallusae" / "artifacts" / "acts" / "nofb")
    with pytest.raises(FileNotFoundError):
        acts_dir(_cfg(tmp_path, reuse_acts=False), "nofb.jsonl")   # reuse off -> no fallback


def test_acts_dir_rejects_stale_cache(tmp_path):
    cfg = _cfg(tmp_path)
    _write_npz(tmp_path / "hallusae" / "artifacts" / "acts" / "old", shape=(43, 1, 3584))
    with pytest.raises(RuntimeError):
        acts_dir(cfg, "old.jsonl")
    _write_npz(tmp_path / "hallusae" / "artifacts" / "acts" / "nogold", keys=("gen_ids",))
    with pytest.raises(RuntimeError):
        acts_dir(cfg, "nogold.jsonl")


# ---------------------------------------------------------- zone modes
GAPPED = sorted(set(range(0, 42, 4)) | set(range(23, 36)))        # stride4+paper


def test_zone_localize_maps_indices_to_layers():
    layers = list(range(0, 21))
    assert is_contiguous(layers) and not is_contiguous(GAPPED)
    zone, idx = resolve_zone("localize", layers, localized=(12, 15))
    assert zone == [12, 15] and idx == (12, 15)


def test_zone_localize_refuses_grid_not_starting_at_L0():
    # contiguous but partial (e.g. --layers paper): gamma at the first column is undefined,
    # so the zone could never start at L23 and the stable phase is missing
    with pytest.raises(RuntimeError, match="starting at L0"):
        resolve_zone("localize", list(range(23, 36)), localized=(0, 5))


def test_zone_localize_refuses_gapped_grid():
    with pytest.raises(RuntimeError, match="contiguous"):
        resolve_zone("localize", GAPPED, localized=(0, 3))


def test_zone_other_modes_clip_to_trained_layers():
    zone, (i0, i1) = resolve_zone("paper", GAPPED)
    assert zone == [23, 35] and GAPPED[i0] == 23 and GAPPED[i1] == 35
    zone, (i0, i1) = resolve_zone("original", GAPPED, original=[8, 38])
    assert zone == [8, 36] and (GAPPED[i0], GAPPED[i1]) == (8, 36)
    zone, _ = resolve_zone("fixed", list(range(42)), fixed=[19, 38])
    assert zone == [19, 38]
    with pytest.raises(RuntimeError):
        zone_indices([1, 3], GAPPED)                               # no trained layer inside
    with pytest.raises(FileNotFoundError):
        resolve_zone("original", GAPPED, original=None)
    with pytest.raises(ValueError):
        resolve_zone("bogus", GAPPED)
