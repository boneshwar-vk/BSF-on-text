"""Every shipped config must load and carry the BSF-specific keys."""
from pathlib import Path

import pytest

from bsf_text.config import load_config
from bsf_text.bsf import variant_name, PROBE_MODES
from bsf_text.bsf_train import assert_generic_dataset, resolve_layers
from bsf_text.stage1_gpe import GPE_SPACES, ZONE_MODES

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_config_loads(path):
    cfg = load_config(path)
    assert not hasattr(cfg, "sae")                                 # Gemma Scope block removed
    variant_name(cfg.bsf.variant)
    assert int(cfg.bsf.n_groups) * int(cfg.bsf.group_size) > 0
    assert_generic_dataset(cfg.bsf.train.dataset, cfg.bsf.train.dataset_config)
    resolve_layers(cfg.bsf.train.layers)
    assert cfg.gpe.space in GPE_SPACES and cfg.stage1.zone_mode in ZONE_MODES
    assert cfg.probe.features in PROBE_MODES
    assert cfg.reuse.acts in (True, False) and cfg.reuse.data in (True, False)
    assert isinstance(float(cfg.bsf.train.lr), float)
    assert cfg.cdla.top_k_blocks > 0 and cfg.gates.smoke.nmse_max > 0
