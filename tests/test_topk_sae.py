"""S=1 paths: VanillaBSF as absolute TopK, the ReLU-TopK SAE, and the S=1 downstream shapes."""
import pytest
import torch

from bsf_text.bsf import (BSFCodec, build_bsf, save_checkpoint, block_features, variant_name,
                          TOPK_VARIANTS)
from bsf_text.stage1_gpe import gpe_features
from bsf_text.stage2_cdla import cdla_scores, cdla_block_scores, CDLAAccumulator
from bsf_text.topk_sae import ReLUTopKSAE

D, G, K = 16, 40, 5


def test_s1_vanilla_is_abs_topk():
    torch.manual_seed(0)
    m, _ = build_bsf("vanilla", D, G, 1, K)
    with torch.no_grad():
        m.b_enc.add_(0.1 * torch.randn(G))
    x = torch.randn(64, D)
    with torch.no_grad():
        z = m.encode(x)[..., 0]
        pre = x @ m.W_enc + m.b_enc
    idx = pre.abs().topk(K, dim=-1).indices
    want = torch.zeros_like(pre).scatter_(1, idx, pre.gather(1, idx))
    assert torch.equal(z, want)
    assert ((z != 0).sum(1) == K).all()
    assert (z < 0).any() and (z > 0).any()                    # signed codes


def _relu(bias):
    torch.manual_seed(0)
    m = ReLUTopKSAE(D, G, 1, K)
    with torch.no_grad():
        m.b_enc.copy_(bias)
        m.b_dec.copy_(0.3 * torch.randn(D))
    return m


def test_relu_topk_exactly_k_when_enough_positive():
    m = _relu(torch.full((G,), 5.0))
    with torch.no_grad():
        z = m.encode(torch.randn(64, D))
    assert z.shape == (64, G, 1)
    assert ((z != 0).sum((1, 2)) == K).all() and (z >= 0).all()


def test_relu_topk_at_most_k():
    b = torch.full((G,), -50.0)
    b[[3, 17]] = 50.0
    m = _relu(b)
    with torch.no_grad():
        z = m.encode(torch.randn(64, D))[..., 0]
    assert ((z != 0).sum(1) <= 2).all() and (z >= 0).all()
    assert (z[:, [3, 17]] > 0).all() and (z != 0).sum() == 128


def test_relu_topk_matches_topk_then_relu():
    m = _relu(0.2 * torch.randn(G, generator=torch.Generator().manual_seed(1)) - 1.0)
    x = torch.randn(128, D)
    with torch.no_grad():
        z = m.encode(x)[..., 0]
        pre = (x - m.b_dec) @ m.W_enc + m.b_enc
    idx = pre.topk(K, dim=-1).indices                          # Gao: TopK, then ReLU
    want = torch.zeros_like(pre).scatter_(1, idx, torch.relu(pre.gather(1, idx)))
    assert torch.equal(z, want)
    assert ((z != 0).sum(1) < K).any()                         # some rows have < K positives


def test_relu_topk_rejects_blocks():
    with pytest.raises(ValueError):
        ReLUTopKSAE(D, G, 2, K)
    with pytest.raises(ValueError):
        build_bsf("relu_topk", D, G, 2, K)
    assert variant_name("ReLUTopKSAE") == "relu_topk" and "relu_topk" in TOPK_VARIANTS


def test_relu_topk_checkpoint_and_codec(tmp_path):
    torch.manual_seed(0)
    m, kw = build_bsf("relu_topk", D, G, 1, K)
    x = torch.randn(512, D) * 4 + 1.5
    mu, scale = x.mean(0), 0.31
    xn = (x - mu) * scale
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(20):
        loss, _ = m.loss(xn)
        opt.zero_grad()
        loss.backward()
        opt.step()
        m.normalize_decoder()
    assert m.b_dec.abs().max() > 0
    save_checkpoint(tmp_path, m, "relu_topk", kw, mu, scale, {"layer": 3})
    c = BSFCodec.load_dir(tmp_path, device="cpu")
    assert c.variant == "relu_topk" and c.block_size == 1
    z = c.encode(x[:9])
    with torch.no_grad():
        xh_n, zn = m.eval()(xn[:9])
    assert torch.allclose(z, zn / scale, atol=1e-6)
    assert torch.allclose(c.decode(z), xh_n / scale + mu, atol=1e-5)       # module forward, raw units
    man = torch.einsum("ngs,gsd->nd", z, c.W_dec_blocks) + c.b_dec
    assert torch.allclose(man, c.decode(z), atol=1e-5)
    assert not torch.allclose(c.b_dec, c.mu)                   # the learned pre-bias is in b_dec


def test_s1_downstream_shapes():
    torch.manual_seed(0)
    m, _ = build_bsf("vanilla", D, G, 1, K)
    c = BSFCodec(m, torch.randn(D), 0.5, "vanilla", device="cpu")
    x = torch.randn(7, D) * 3
    z = c.encode(x)
    assert z.shape == (7, G, 1)
    assert gpe_features(z, "block_norm").shape == (7, G)
    assert gpe_features(z, "coords").shape == (7, G)
    assert torch.equal(gpe_features(z, "block_norm"), gpe_features(z, "coords").abs())
    zb = z[:, :10]
    assert torch.equal(block_features(zb, "block_norm"), zb[..., 0].abs())
    assert torch.equal(block_features(zb, "coords"), zb[..., 0])
    dirs = torch.ones(10, 1)
    assert torch.equal(block_features(zb, "proj", dirs), zb[..., 0])
    dv = torch.randn(D)
    C = cdla_block_scores(z[0], c.W_dec_blocks, dv)
    assert torch.allclose(C, cdla_scores(z[0, :, 0], c.W_dec_blocks[:, 0], dv), atol=1e-6)
    acc = CDLAAccumulator([4, 5], G, device="cpu")
    for l in (4, 5):
        for i in range(7):
            acc.update(l, cdla_block_scores(z[i], c.W_dec_blocks, dv))
    top = acc.top_k_pooled(6, block_size=1)
    assert len(top) == 6 and all(t["block_size"] == 1 and t["layer"] in (4, 5) for t in top)
