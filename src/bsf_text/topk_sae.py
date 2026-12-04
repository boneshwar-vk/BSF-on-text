"""Standard ReLU-TopK sparse autoencoder (Gao et al. 2024), as a baseline.

Written here, outside `_vendor`: it is not part of Goodfire's library. It subclasses
the vendored `BSF` base with block size 1 so the trainer, the checkpoint format and
`BSFCodec` treat it like any other variant.

    pre   = (x - b_dec) @ W_enc + b_enc
    z     = TopK(relu(pre))                  at most l0 non-zeros, all >= 0
    x_hat = z @ W_dec + b_dec

TopK-then-ReLU (Gao) and ReLU-then-TopK give the same code: a selected negative
pre-activation becomes 0 either way.

Differences from Gao et al.: the decoder is renormalised after each step (as the
vendored trainer does) with no gradient projection, and `b_dec` starts at 0 in the
normalised space, i.e. at the data mean, not at the geometric median.
"""
import torch
import torch.nn as nn

from ._vendor.bsf.base import BSF, group_topk, unit_blocks


class ReLUTopKSAE(BSF):
    def __init__(self, d, n_groups, group_size=1, l0=32):
        if group_size != 1:
            raise ValueError(f"relu_topk is a scalar-latent SAE: group_size must be 1, got {group_size}")
        super().__init__(d, n_groups, 1)
        self.l0 = l0
        W = unit_blocks(torch.randn(n_groups, d), n_groups, 1)       # same init as VanillaBSF
        self.W_dec = nn.Parameter(W)
        self.W_enc = nn.Parameter(W.t().clone())
        self.b_enc = nn.Parameter(torch.zeros(n_groups))
        self.b_dec = nn.Parameter(torch.zeros(d))

    def preact(self, x):
        """[N, G, 1] non-negative pre-TopK codes."""
        return torch.relu((x - self.b_dec) @ self.W_enc + self.b_enc).unsqueeze(-1)

    def encode(self, x):
        a = self.preact(x)
        return a * group_topk(a.norm(dim=-1), self.l0).unsqueeze(-1)

    def decode(self, z):
        return z.flatten(1) @ self.W_dec + self.b_dec

    def loss(self, x, target=None):
        target = x if target is None else target
        x_hat, _ = self(x)
        recon = (target - x_hat).pow(2).mean()
        return recon, {'recon': recon.item()}
