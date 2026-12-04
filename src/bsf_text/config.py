"""Single source of truth for hyperparameters. Never inline a constant."""
from __future__ import annotations
import os
from pathlib import Path
from types import SimpleNamespace
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = REPO_ROOT / "artifacts"
RESULTS = REPO_ROOT / "results"
DECISIONS = REPO_ROOT / "decisions.log"


def _ns(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_ns(v) for v in obj]
    return obj


def hallusae_root(cfg) -> Path:
    """The ORIGINAL hallusae/ tree, read-only. env HALLUSAE_ROOT overrides the config."""
    env = os.environ.get("HALLUSAE_ROOT")
    reuse = getattr(cfg, "reuse", None)
    raw = env or (getattr(reuse, "hallusae_root", None) if reuse else None) or "../hallusae"
    p = Path(raw).expanduser()
    return (p if p.is_absolute() else (REPO_ROOT / p)).resolve()


def load_config(path: str | os.PathLike | None = None) -> SimpleNamespace:
    path = Path(path) if path else REPO_ROOT / "configs" / "default.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    cfg = _ns(raw)
    cfg.paths = _ns({"root": REPO_ROOT, "artifacts": ARTIFACTS, "results": RESULTS,
                     "bsf": ARTIFACTS / "bsf"})
    cfg.paths.hallusae_root = hallusae_root(cfg)
    # Only OUR roots are ever created. The original tree is never written to.
    ARTIFACTS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    return cfg


def log_decision(section: str, message: str) -> None:
    """Append an ambiguity resolution to decisions.log (a judgment call the paper leaves open)."""
    import datetime
    line = f"{datetime.datetime.now().isoformat(timespec='seconds')}  [{section}]  {message}\n"
    with open(DECISIONS, "a") as f:
        f.write(line)
    print(f"[decision] {section}: {message}")


# --------------------------------------------- reuse of the original's cache
_VALIDATED: set = set()


def _reuse_flag(cfg, key: str) -> bool:
    reuse = getattr(cfg, "reuse", None)
    return bool(getattr(reuse, key, False)) if reuse is not None else False


def validate_acts_dir(d: Path, n_layers: int = 42, d_model: int = 3584) -> None:
    """Reject a cache that is not [n_layers, T, d_model] with gen_ids/gold_ids.

    Caches built before the hallusae review fixes (HF `hidden_states`, no gold_ids)
    fail here instead of silently feeding a different layer-41 state downstream.
    """
    import numpy as np
    key = (str(d), n_layers, d_model)
    if key in _VALIDATED:
        return
    files = sorted(d.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"activation cache {d} contains no *.npz")
    z = np.load(files[0])
    missing = {"acts", "gen_ids", "gold_ids"} - set(z.files)
    if missing:
        raise RuntimeError(f"{files[0]}: missing keys {sorted(missing)} (stale cache?)")
    sh = z["acts"].shape
    if len(sh) != 3 or sh[0] != n_layers or sh[2] != d_model:
        raise RuntimeError(f"{files[0]}: acts shape {sh}, expected [{n_layers}, T, {d_model}]")
    _VALIDATED.add(key)


def acts_dir(cfg, data_path) -> Path:
    """Where the cached resid_post for `data_path` lives. READ-ONLY use.

    1. bsf_text/artifacts/acts/<stem>        (our own cache, from our 02)
    2. <hallusae_root>/artifacts/acts/<stem>      (the original's, if reuse.acts)
    02_cache_activations.py and 07 keep WRITING to (1) only.
    """
    stem = Path(str(data_path)).stem
    n_layers = int(getattr(cfg.activations, "n_layers", 42))
    d_model = int(getattr(cfg.activations, "d_model", 3584))
    own = Path(cfg.paths.artifacts) / "acts" / stem
    tried = [own]
    if own.is_dir():
        validate_acts_dir(own, n_layers, d_model)
        return own
    if _reuse_flag(cfg, "acts"):
        src = Path(cfg.paths.hallusae_root) / "artifacts" / "acts" / stem
        tried.append(src)
        if src.is_dir():
            validate_acts_dir(src, n_layers, d_model)
            return src
    raise FileNotFoundError(
        f"No activation cache for {stem!r}; tried {[str(t) for t in tried]}. "
        "Run scripts/02_cache_activations.py, or set reuse.acts / HALLUSAE_ROOT.")


def data_path(cfg, path) -> str:
    """Resolve a --data argument. Falls back to <hallusae_root>/artifacts/<name> if reuse.data."""
    p = Path(str(path))
    if p.exists():
        return str(p)
    if _reuse_flag(cfg, "data"):
        for cand in (Path(cfg.paths.hallusae_root) / p,
                     Path(cfg.paths.hallusae_root) / "artifacts" / p.name):
            if cand.exists():
                print(f"[reuse] {path} -> {cand} (original hallusae, read-only)")
                return str(cand)
    raise FileNotFoundError(f"{path} not found (reuse.data={_reuse_flag(cfg, 'data')})")


def own_output_dir(cfg, input_path) -> Path:
    """Directory for outputs derived from `input_path` (written next to it), unless
    that is inside the ORIGINAL hallusae tree: then our own artifacts/ instead."""
    d = Path(str(input_path)).resolve().parent
    root = Path(cfg.paths.hallusae_root).resolve()
    if d == root or root in d.parents:
        print(f"NOTE: {input_path} is inside the original hallusae tree (read-only); "
              f"writing derived outputs to {cfg.paths.artifacts}")
        return Path(cfg.paths.artifacts)
    return d
