# Vendored: Goodfire Block-Sparse Featurizer (`bsf`)

- Upstream: https://github.com/goodfire-ai/block-sparse-featurizer
- Commit: `219f121ea82d2b19200d1dac918396e6058d7eb9`
- Licence: MIT, "Copyright (c) 2025 Goodfire". `LICENSE` in this directory is the
  upstream file copied verbatim; it must travel with these files.

## Files

| file | sha256 (vendored == upstream unless noted) | status |
|---|---|---|
| `base.py` | `4d873a68093462dcc0e16bfcd6ddadc6d00e97960d61d0e7460fb093fa14df80` | byte-identical |
| `vanilla.py` | `2463ae99a6eb88b2204e146a5b407bcfb6a4ed38716cded4e4b12aef3f3acd98` | byte-identical |
| `grassmannian.py` | `c27bd74df37b9d287ca4d0859a6ebf80da272dd0418f76eb754ce82eaa5aaeb8` | byte-identical |
| `group_lasso.py` | `4a942fe3735847983c430c8095568333986e592887cbaf9ebceeba083fd2e6ea` | byte-identical |
| `kernels.py` | `78e44559ac81863825d31dc47dbf1c943c5b7f06a08516a2d8a1b099e9d48b43` | byte-identical |
| `train.py` | `d36b897f45d517acf5c82b3701230eff0fb1a21184e396ccaa1fc070740af6f1` | byte-identical |
| `LICENSE` (repo root upstream) | `8f203fe135347c3a1c997bfdeab1ddee5e97f02662edad135d19e63333d76961` | byte-identical |
| `__init__.py` | upstream `a37e245dbff59f451a47dd934fc5f899de79210a1c75f524063dbbc6cfe0bcc8`, vendored `286a28a43dea7d9147d236c4d43300762f5fdeb8d5e70c23458e8cc9682783fa` | **rewritten (trimmed)** |

Verify with `sha256sum *.py LICENSE` in this directory.

## Deviations

1. **`__init__.py` trimmed.** Upstream line 17 runs `from . import data, kernels, viz`.
   `data.py` calls `np.load('pos_mean.npy')` at import time (a DINO positional
   mean) and `viz.py` imports matplotlib/mpl_toolkits. Neither applies to LM
   activations, so the vendored `__init__` imports only `base`, `vanilla`,
   `grassmannian`, `group_lasso`, `train` and `kernels`, and drops `data` and
   `viz` from `__all__`. The docstring was reworded to say so.
2. **Not vendored:** `data.py`, `viz.py`, `pos_mean.npy`, the notebooks/starters,
   `rabbit.npz`, upstream `pyproject.toml` (which pins `transformers` and
   `scikit-learn` as hard dependencies).
3. **No import edits.** Every intra-package import in the six core files is
   relative (`from .base import ...`), so none needed changing.

Runtime dependencies of the vendored code: `torch`, `einops`.

All HalluSAE-specific logic (input normalisation, raw-unit codes, the streaming
trainer, checkpoint format) lives in `bsf_text/bsf.py` and
`bsf_text/bsf_train.py`, never in this directory.
