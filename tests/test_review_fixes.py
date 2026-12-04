"""Regression tests for the issues found in the independent review (verification agent D)."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from bsf_text.bsf import (build_bsf, check_manifest_compatible, save_checkpoint,
                              sha256_file, update_manifest)
from bsf_text.config import own_output_dir

ROOT = Path(__file__).resolve().parents[1]


def test_bare_pytest_collects_only_tests():
    """scripts/00_smoke_test.py matches pytest's *_test.py pattern and calls argparse
    at import; a bare `python -m pytest` from bsf_text/ must not collect it."""
    try:
        import tomllib
    except ModuleNotFoundError:                       # python 3.10
        pytest.skip("tomllib needs python >= 3.11")
    conf = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert conf["tool"]["pytest"]["ini_options"]["testpaths"] == ["tests"]


def test_own_output_dir_never_inside_original(tmp_path):
    orig = tmp_path / "hallusae"
    (orig / "artifacts").mkdir(parents=True)
    ours = tmp_path / "bsf_text" / "artifacts"
    ours.mkdir(parents=True)
    cfg = SimpleNamespace(paths=SimpleNamespace(hallusae_root=orig, artifacts=ours))
    assert own_output_dir(cfg, orig / "artifacts" / "halueval_1800.jsonl") == ours
    assert own_output_dir(cfg, orig / "x.jsonl") == ours
    elsewhere = tmp_path / "data"
    elsewhere.mkdir()
    assert own_output_dir(cfg, elsewhere / "h.jsonl") == elsewhere.resolve()
    # a sibling whose name merely starts with the original's name is not inside it
    sib = tmp_path / "hallusae_other"
    sib.mkdir()
    assert own_output_dir(cfg, sib / "h.jsonl") == sib.resolve()


def test_manifest_mismatch_detected_before_training(tmp_path):
    m, kw = build_bsf("vanilla", 8, 4, 2, 1)
    wf = save_checkpoint(tmp_path / "l0", m, "vanilla", kw, torch.zeros(8), 1.0, {"layer": 0})
    meta = {"run_name": "r", "variant": "vanilla", "n_groups": 4, "group_size": 2, "l0": 1}
    path = tmp_path / "manifest.json"
    check_manifest_compatible(path, meta)                      # no manifest yet: fine
    update_manifest(path, meta, 0, {"dir": str(tmp_path / "l0"), "weights": wf.name,
                                    "sha256": sha256_file(wf)})
    check_manifest_compatible(path, meta)                      # same run: fine
    with pytest.raises(RuntimeError, match="n_groups"):
        check_manifest_compatible(path, dict(meta, n_groups=8))
    with pytest.raises(RuntimeError, match="n_groups"):
        update_manifest(path, dict(meta, n_groups=8), 1, {})
