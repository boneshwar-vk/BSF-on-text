"""Goodfire Block-Sparse Featurizer (BSF) adapter. Replaces hallusae's sae.py.

Everything HalluSAE needs from a BSF goes through `BSFCodec`; nothing downstream
touches the vendored library (`_vendor/bsf`) directly.

Normalisation (stored per layer in the checkpoint, never re-estimated here):

    x_n   = (x - mu_l) * s_l            s_l = sqrt(d / E||x - mu_l||^2), so E||x_n||^2 = d
    z     = bsf.encode(x_n)             normalised-space code   [N, G, S]
    z_raw = z / s_l                     RAW-UNIT code            <- what encode() returns
    x_hat = z_raw.flatten @ W_dec + mu_l

W_dec has unit-norm atom rows, so `z_raw @ W_dec` is in raw resid_post units --
the same scale convention as Gemma Scope's `s @ W_dec`. The BSF has NO decoder
bias; mu_l plays the role of Gemma Scope's b_dec and is never attributed to a block.

Three traps:
  * bsf.encode only accepts 2-D (N, d) input. HalluSAE encodes 1-D vectors; this
    wrapper reshapes any leading shape.
  * bsf.encode does not run under no_grad, and GroupLassoBSF MUTATES buffers in
    train() mode (theta init, bandwidth EMA). The codec is always .eval() + no_grad.
  * Run in float32, as with the SAE.
"""
from __future__ import annotations
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Dict

import torch

from ._vendor.bsf import VanillaBSF, GroupLassoBSF, GrassmannianBSF
from .config import REPO_ROOT
from .topk_sae import ReLUTopKSAE

BSF_UPSTREAM = "https://github.com/goodfire-ai/block-sparse-featurizer"
BSF_COMMIT = "219f121ea82d2b19200d1dac918396e6058d7eb9"
HOOK = "resid_post: forward hook on model.model.layers[l] output (bsf_text.model)"

VARIANTS = {"vanilla": VanillaBSF, "group_lasso": GroupLassoBSF, "grassmannian": GrassmannianBSF,
            "relu_topk": ReLUTopKSAE}
_CLS_TO_NAME = {c.__name__: n for n, c in VARIANTS.items()}
# l0 blocks active per token (relu_topk: at most l0, a selected unit can be 0 after ReLU)
TOPK_VARIANTS = ("vanilla", "grassmannian", "relu_topk")
_MU_KEY, _SCALE_KEY = "_bsf_text.mu", "_bsf_text.scale"
# Reserved tensor names written by earlier versions of this package. Read-only support.
_LEGACY_KEYS = (("_hallusae_bsf.mu", "_hallusae_bsf.scale"),)
_MAX_ROOT_DEPTH = 4       # how far above a manifest its repo root is looked for
PROBE_MODES = ("block_norm", "coords", "proj")


def variant_name(v: str) -> str:
    """Accept 'vanilla' or 'VanillaBSF'."""
    if v in VARIANTS:
        return v
    if v in _CLS_TO_NAME:
        return _CLS_TO_NAME[v]
    raise ValueError(f"unknown BSF variant {v!r}; choose from {sorted(VARIANTS)}")


def build_bsf(variant: str, d: int, n_groups: int, group_size: int, l0: int,
              extra: dict | None = None):
    """Construct an untrained vendored BSF. Returns (module, constructor kwargs)."""
    name = variant_name(variant)
    kw = {"d": int(d), "n_groups": int(n_groups), "group_size": int(group_size)}
    if name == "group_lasso":
        kw["target_l0"] = int(l0)
        for k, v in (extra or {}).items():
            if k in ("coef", "gain", "bandwidth", "dual_lr"):
                kw[k] = float(v)
            elif k == "kernel":
                kw[k] = str(v)
    else:
        kw["l0"] = int(l0)
    return VARIANTS[name](**kw), kw


def sha256_file(path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------ checkpoint I/O
def save_checkpoint(outdir, model, variant: str, kwargs: dict, mu: torch.Tensor,
                    scale: float, meta: dict | None = None) -> Path:
    """Write <outdir>/bsf.safetensors (.pt if safetensors is missing) + bsf_config.json."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().float().cpu().contiguous() if v.is_floating_point()
               else v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    tensors[_MU_KEY] = mu.detach().float().cpu().contiguous()
    tensors[_SCALE_KEY] = torch.tensor(float(scale), dtype=torch.float32)
    try:
        from safetensors.torch import save_file
        wfile = outdir / "bsf.safetensors"
        save_file(tensors, str(wfile))
    except ImportError:
        wfile = outdir / "bsf.pt"
        torch.save(tensors, wfile)
    conf = {"variant": variant_name(variant), "cls": type(model).__name__, "kwargs": kwargs,
            "d_model": int(kwargs["d"]), "n_groups": int(kwargs["n_groups"]),
            "group_size": int(kwargs["group_size"]), "scale": float(scale),
            "weights": wfile.name, "weights_sha256": sha256_file(wfile),
            "normalisation": "x_n=(x-mu)*scale; encode returns z/scale (raw units); "
                             "x_hat = z_raw.flatten @ W_dec + mu",
            "hook": HOOK, "bsf_upstream": BSF_UPSTREAM, "bsf_commit": BSF_COMMIT}
    conf.update(meta or {})
    _atomic_write_json(outdir / "bsf_config.json", conf)
    return wfile


def _load_tensors(wfile: Path) -> dict:
    if wfile.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(wfile))
    return torch.load(wfile, map_location="cpu", weights_only=True)


# ------------------------------------------------------------------ codec
class BSFCodec:
    """Inference wrapper for one layer's trained BSF. All quantities in RAW resid units."""

    def __init__(self, model, mu: torch.Tensor, scale: float, variant: str, device="cuda:0",
                 layer: int | None = None):
        self.device = device
        self.model = model.to(device).float().eval()        # .eval(): GroupLasso trap
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.mu = mu.to(device, torch.float32)
        self.scale = float(scale)
        self.variant = variant_name(variant)
        self.layer = layer
        self.n_blocks = int(model.n_groups)
        self.block_size = int(model.group_size)
        self.d_model = int(model.d)
        self.d_code = self.n_blocks * self.block_size
        with torch.no_grad():
            # (G*S, d); Grassmannian re-derives this by QR, so compute it once.
            self._W = model.decoder_atoms().detach().float().contiguous()
        # The un-attributed bias in raw units. mu for the BSF variants (no decoder bias);
        # relu_topk has a learned pre-bias b_dec in normalised units on top of it.
        bd = getattr(model, "b_dec", None)
        self.b_dec = self.mu if bd is None else self.mu + bd.detach().float() / self.scale

    # -- loading ----------------------------------------------------------
    @classmethod
    def load_dir(cls, layer_dir, device="cuda:0", expect_sha256: str | None = None) -> "BSFCodec":
        layer_dir = Path(layer_dir)
        conf = json.loads((layer_dir / "bsf_config.json").read_text())
        wfile = layer_dir / conf["weights"]
        if expect_sha256:
            got = sha256_file(wfile)
            if got != expect_sha256:
                raise RuntimeError(f"{wfile}: sha256 {got} != manifest {expect_sha256}")
        t = _load_tensors(wfile)
        for mk, sk in ((_MU_KEY, _SCALE_KEY),) + _LEGACY_KEYS:
            if mk in t and sk in t:
                mu, scale = t.pop(mk), float(t.pop(sk))
                break
        else:
            raise RuntimeError(f"{wfile.name}: no normalisation tensors ({_MU_KEY}, {_SCALE_KEY}) "
                               "in the weights file; not a checkpoint of this package")
        model, _ = build_bsf(conf["variant"], conf["kwargs"]["d"], conf["kwargs"]["n_groups"],
                             conf["kwargs"]["group_size"],
                             conf["kwargs"].get("l0", conf["kwargs"].get("target_l0")),
                             {k: v for k, v in conf["kwargs"].items()
                              if k not in ("d", "n_groups", "group_size", "l0", "target_l0")})
        model.load_state_dict(t)
        return cls(model, mu, scale, conf["variant"], device, conf.get("layer"))

    @classmethod
    def load(cls, entry: dict, device="cuda:0", verify: bool = True) -> "BSFCodec":
        """entry: one manifest layer entry (see bsf_train.manifest_entry)."""
        return cls.load_dir(entry.get("_abs_dir") or resolve_path(entry["dir"]), device,
                            entry.get("sha256") if verify else None)

    # -- forward ----------------------------------------------------------
    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., d] raw resid_post (any leading shape, 1-D ok) -> z_raw: [..., G, S]."""
        x = torch.as_tensor(x).to(self.device, torch.float32)
        lead = x.shape[:-1]
        xn = (x.reshape(-1, self.d_model) - self.mu) * self.scale
        z = self.model.encode(xn) / self.scale
        return z.reshape(*lead, self.n_blocks, self.block_size)

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z_raw: [..., G, S] -> x_hat: [..., d] raw units."""
        lead = z.shape[:-2]
        return z.reshape(*lead, self.d_code) @ self._W + self.b_dec

    @torch.no_grad()
    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        return z, self.decode(z)

    @staticmethod
    def block_norms(z: torch.Tensor) -> torch.Tensor:
        """[..., G, S] -> [..., G]: how strongly each concept is present."""
        return z.norm(dim=-1)

    @property
    def W_dec_blocks(self) -> torch.Tensor:
        """[G, S, d] decoder atoms (unit-norm rows)."""
        return self._W.view(self.n_blocks, self.block_size, self.d_model)

    def free(self):
        for a in ("model", "_W", "mu", "b_dec"):
            setattr(self, a, None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ------------------------------------------------------- probe features
def feature_dim(mode: str, block_size: int) -> int:
    if mode not in PROBE_MODES:
        raise ValueError(f"probe.features must be one of {PROBE_MODES}, got {mode!r}")
    return block_size if mode == "coords" else 1


@torch.no_grad()
def block_features(zb: torch.Tensor, mode: str, dirs: torch.Tensor | None = None) -> torch.Tensor:
    """zb: [..., k, S] codes of the k selected blocks -> [..., k * feature_dim].

    block_norm : ||z_g||               (k)    non-negative, 0 when the block is off
    coords     : z_g flattened         (k*S)  signed, basis-dependent for Vanilla
    proj       : z_g . u_g             (k)    u_g = Stage-2 mean contrast direction
    """
    feature_dim(mode, zb.shape[-1])
    if mode == "block_norm":
        return zb.norm(dim=-1)
    if mode == "coords":
        return zb.reshape(*zb.shape[:-2], zb.shape[-2] * zb.shape[-1])
    if dirs is None:
        raise ValueError("probe.features=proj needs the Stage-2 contrast directions")
    return (zb * dirs.to(zb)).sum(-1)


# ----------------------------------------------------------- manifest
def resolve_path(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def _atomic_write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load_manifest(path, layers=None) -> dict:
    """results/bsf_variants.json -> dict with m['layers'] = {int layer: entry}.

    Raises if any requested layer has no trained BSF (never guess a substitute).
    """
    path = resolve_path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Train BSFs first: scripts/09_train_bsf.py")
    m = json.loads(path.read_text())
    m["layers"] = {int(k): v for k, v in m.get("layers", {}).items()}
    # A manifest written under another repo root stores `dir` relative to THAT root.
    # It lives somewhere below that root (results/, results/manifests/), so walk up its
    # parents until <parent>/<dir> exists. In memory only.
    roots = [REPO_ROOT] + list(path.parents)[:_MAX_ROOT_DEPTH]
    for e in m["layers"].values():
        if not isinstance(e, dict) or "dir" not in e:
            continue
        for root in ([Path(e["dir"])] if Path(e["dir"]).is_absolute() else [r / e["dir"] for r in roots]):
            if root.is_dir():
                e["_abs_dir"] = str(root)
                break
    if layers is not None:
        missing = [l for l in layers if l not in m["layers"]]
        if missing:
            raise RuntimeError(f"No trained BSF for layers {missing} in {path}")
    return m


def save_manifest(path, manifest: dict) -> None:
    """Atomic write (tmp + rename) so a crash mid-run never leaves a torn manifest."""
    drop = lambda d: {k: v for k, v in d.items() if not str(k).startswith("_")}
    out = drop(manifest)
    out["layers"] = {str(k): drop(v) if isinstance(v, dict) else v
                     for k, v in sorted(manifest.get("layers", {}).items(),
                                        key=lambda kv: int(kv[0]))}
    _atomic_write_json(resolve_path(path), out)


_RUN_KEYS = ("run_name", "variant", "n_groups", "group_size", "l0", "train_data",
             "seed", "train_opts")


def with_opt_defaults(opts):
    """train_opts as written by any version of the trainer, for COMPARISON: the keys that
    were added later are filled in with the value that reproduces the earlier behaviour
    (auxk.batch_frac: 1.0, all_dead_from_step: None).

    The trainer does not WRITE these keys while they have that value (bsf_train.train_opts),
    so a run made with the defaults has the same train_opts as one made by an earlier
    release and is accepted by it. A file that does carry the key at its default (written
    by the one release that always wrote it) compares equal as well."""
    if not isinstance(opts, dict):
        return opts
    out = dict(opts)
    out.setdefault("all_dead_from_step", None)
    if isinstance(out.get("auxk"), dict) and "batch_frac" not in out["auxk"]:
        out["auxk"] = dict(out["auxk"], batch_frac=1.0)
    return out


def check_manifest_compatible(path, meta: dict) -> None:
    """Raise if an existing manifest at `path` belongs to a different run.

    09_train_bsf.py calls this BEFORE training, so a mismatch fails in seconds
    instead of after hours of training (update_manifest repeats the check).
    """
    path = resolve_path(path)
    if not path.exists():
        return
    m = load_manifest(path)
    for k in _RUN_KEYS:
        if k in m and k in meta and with_opt_defaults(m[k]) != with_opt_defaults(meta[k]):
            raise RuntimeError(f"manifest {path} has {k}={m[k]!r}, this run has {meta[k]!r}. "
                               "Use a different manifest (--manifest / bsf.manifest), or move "
                               "the old one away.")


def update_manifest(path, meta: dict, layer: int, entry: dict) -> dict:
    """Read-modify-write one layer. Run-level meta must match an existing manifest."""
    path = resolve_path(path)
    check_manifest_compatible(path, meta)
    m = load_manifest(path) if path.exists() else {"layers": {}}
    m.update({k: v for k, v in meta.items() if k != "layers"})
    m["layers"][int(layer)] = entry
    save_manifest(path, m)
    return m


def manifest_layers(m: dict) -> list:
    return sorted(int(l) for l in m["layers"])


def describe(manifest: dict) -> str:
    """One-line label for tables, e.g. 'vanilla G=131072 S=1 l0=32 auxk'."""
    out = (f"{manifest.get('variant')} G={manifest.get('n_groups')} "
           f"S={manifest.get('group_size')} l0={manifest.get('l0')}")
    ax = (manifest.get("train_opts") or {}).get("auxk") or {}
    return out + (" auxk" if ax.get("enabled") else "")
