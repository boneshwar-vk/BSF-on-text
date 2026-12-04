"""Checkpoints and manifests written by the package under its earlier name must still load."""
import json

import pytest
import torch

from bsf_text.bsf import (BSFCodec, build_bsf, load_manifest, save_checkpoint, save_manifest,
                          sha256_file, _load_tensors, _MU_KEY, _SCALE_KEY, _LEGACY_KEYS)

D = 12


def _write(dirpath, seed=0):
    torch.manual_seed(seed)
    model, kw = build_bsf("vanilla", D, 6, 2, 2)
    wf = save_checkpoint(dirpath, model, "vanilla", kw, torch.randn(D), 0.4, {"layer": 7})
    return model, wf


def _resave(wf, tensors):
    from safetensors.torch import save_file
    save_file(tensors, str(wf))


def test_legacy_tensor_keys_load(tmp_path):
    _, wf = _write(tmp_path / "new")
    _, wf_old = _write(tmp_path / "old")
    t = _load_tensors(wf_old)
    old_mu, old_scale = _LEGACY_KEYS[0]
    t[old_mu], t[old_scale] = t.pop(_MU_KEY), t.pop(_SCALE_KEY)
    _resave(wf_old, t)
    assert _MU_KEY not in _load_tensors(wf_old)
    x = torch.randn(5, D) * 3
    new = BSFCodec.load_dir(tmp_path / "new", device="cpu")
    old = BSFCodec.load_dir(tmp_path / "old", device="cpu")
    assert old.scale == pytest.approx(0.4) and torch.equal(old.mu, new.mu)
    assert torch.equal(old.encode(x), new.encode(x))
    assert torch.equal(old.decode(old.encode(x)), new.decode(new.encode(x)))
    # neither pair present: a clear error, not a KeyError deep inside
    t.pop(old_mu), t.pop(old_scale)
    _resave(wf_old, t)
    with pytest.raises(RuntimeError, match="normalisation"):
        BSFCodec.load_dir(tmp_path / "old", device="cpu")


def test_old_manifest_relative_dirs_resolve(tmp_path):
    root = tmp_path / "old"                                 # another repo root
    rel = "artifacts/bsf/run/layer_07"
    _, wf = _write(root / rel)
    mpath = root / "results" / "m.json"
    mpath.parent.mkdir(parents=True)
    mpath.write_text(json.dumps({"run_name": "run", "variant": "vanilla", "n_groups": 6,
                                 "group_size": 2, "l0": 2,
                                 "layers": {"7": {"dir": rel, "weights": wf.name,
                                                  "sha256": sha256_file(wf)}}}))
    m = load_manifest(mpath, [7])
    assert m["layers"][7]["dir"] == rel                      # the stored value is untouched
    c = BSFCodec.load(m["layers"][7], device="cpu", verify=True)
    assert c.layer == 7 and c.encode(torch.randn(D)).shape == (6, 2)
    out = tmp_path / "copy.json"
    save_manifest(out, m)
    text = out.read_text()
    assert "_abs_dir" not in text and str(tmp_path) not in text


@pytest.mark.parametrize("where", ["results/m.json", "results/manifests/m.json", "m.json",
                                   "results/a/b/m.json"])
def test_manifest_from_another_root_any_depth(tmp_path, where):
    """Presets write results/manifests/<name>.json; the earlier runs wrote results/<name>.json.
    Both must resolve `dir` against the repo root the manifest lives in."""
    root = tmp_path / "other_repo"
    rel = "artifacts/bsf/run/layer_07"
    _, wf = _write(root / rel)
    mpath = root / where
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps({"run_name": "run", "variant": "vanilla", "n_groups": 6,
                                 "group_size": 2, "l0": 2,
                                 "layers": {"7": {"dir": rel, "weights": wf.name,
                                                  "sha256": sha256_file(wf)}}}))
    m = load_manifest(mpath, [7])
    assert m["layers"][7]["_abs_dir"] == str(root / rel)
    assert BSFCodec.load(m["layers"][7], device="cpu").layer == 7


def test_manifest_root_search_is_bounded(tmp_path):
    root = tmp_path / "other_repo"
    rel = "artifacts/bsf/run/layer_07"
    _, wf = _write(root / rel)
    deep = root / "a" / "b" / "c" / "d" / "e" / "m.json"           # 5 levels below the root
    deep.parent.mkdir(parents=True)
    deep.write_text(json.dumps({"layers": {"7": {"dir": rel, "weights": wf.name}}}))
    m = load_manifest(deep)
    assert "_abs_dir" not in m["layers"][7]                       # not found: no guess
    with pytest.raises(FileNotFoundError):
        BSFCodec.load(m["layers"][7], device="cpu")
