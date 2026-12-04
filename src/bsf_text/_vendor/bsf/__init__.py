"""bsf — block-sparse featurizers (vendored from Goodfire, MIT; see VENDORED.md).

TRIMMED __init__: upstream's `from . import data, kernels, viz` is dropped.
`data` loads a DINO pos_mean.npy at import time and `viz` imports matplotlib;
neither is needed for language-model activations. Every other module in this
directory is byte-identical to upstream commit 219f121e.

    VanillaBSF      free encoder + per-sample block TopK
    GrassmannianBSF tied orthonormal frames + block TopK
    GroupLassoBSF   free encoder + block JumpReLU gate, theta learned by STE,
                    sparsity set as a target L0
"""
from .base import BSF
from .vanilla import VanillaBSF
from .grassmannian import GrassmannianBSF
from .group_lasso import GroupLassoBSF
from .train import train, recon_r2
from . import kernels

__all__ = [
    'BSF', 'VanillaBSF', 'GrassmannianBSF', 'GroupLassoBSF',
    'train', 'recon_r2', 'kernels',
]
