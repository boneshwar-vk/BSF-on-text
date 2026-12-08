"""One interface for everything that is compared: trained BSFs / TopK SAEs, the Gemma
Scope SAE and the raw residual stream.

A featurizer maps a residual vector x [..., d] to codes z [..., n_units, unit_size] and
back. All tensors are in RAW residual units, float32.

    BSFFeaturizer         any trained variant (vanilla, grassmannian, group_lasso, relu_topk)
    GemmaScopeFeaturizer  JumpReLU SAE; unit_size 1, codes >= 0
    RawFeaturizer         identity; n_units = d, unit_size 1, not sparse

Command-line spec:  NAME:KIND[:ARG][,key=val...]

    raw:raw
    gscope:gemmascope:variants=path/to/sae_variants.json
    topk:bsf:results/manifests/b_topk_s1.json
    bsf4c:bsf:results/manifests/b_bsf_s4.json,space=coords

KIND bsf: ARG is the manifest (repo-relative or absolute; a manifest of another repo
root works, see bsf.load_manifest). KIND gemmascope: opts variants=, dir= (local
directory), l0=, width=, repo=; defaults from cfg.external.gemma_scope. Any kind:
space=unit_norm|coords overrides the default feature space.

Grassmannian codecs re-run a QR of the whole decoder on every encode call (vendored
behaviour). Callers therefore encode in chunks of at least 4,096 tokens.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .bsf import BSFCodec, describe, load_manifest, manifest_layers, sha256_file
from .config import REPO_ROOT

KINDS = ("raw", "gemmascope", "bsf")
SPACES = ("unit_norm", "coords")
_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


@dataclass
class FeaturizerSpec:
    name: str
    kind: str
    arg: str | None = None
    opts: dict = field(default_factory=dict)


def parse_spec(s: str) -> FeaturizerSpec:
    parts = s.split(":", 2)
    if len(parts) < 2:
        raise ValueError(f"featurizer spec {s!r}: expected NAME:KIND[:ARG][,key=val...]")
    name, kind = parts[0], parts[1]
    if not _NAME.match(name):
        raise ValueError(f"featurizer name {name!r} must match [A-Za-z0-9_.-]+")
    if kind not in KINDS:
        raise ValueError(f"featurizer kind {kind!r} must be one of {KINDS}")
    arg, opts = None, {}
    for tok in (parts[2].split(",") if len(parts) == 3 and parts[2] else []):
        if "=" in tok:
            k, v = tok.split("=", 1)
            opts[k.strip()] = v.strip()
        elif arg is None:
            arg = tok.strip()
        else:
            raise ValueError(f"featurizer spec {s!r}: more than one positional argument")
    if kind == "bsf" and not arg:
        raise ValueError(f"featurizer spec {s!r}: kind bsf needs the manifest path")
    if kind == "raw" and arg:
        raise ValueError(f"featurizer spec {s!r}: kind raw takes no argument")
    if "space" in opts and opts["space"] not in SPACES:
        raise ValueError(f"space must be one of {SPACES}, got {opts['space']!r}")
    return FeaturizerSpec(name, kind, arg, opts)


def parse_specs(specs) -> list:
    out = [parse_spec(s) for s in specs]
    names = [s.name for s in out]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"duplicate featurizer names {dup}")
    return out


def spec_layers(spec: FeaturizerSpec, n_layers: int = 42) -> list:
    """Layers this featurizer exists for: the manifest's layers for a BSF, else all."""
    if spec.kind == "bsf":
        return manifest_layers(load_manifest(spec.arg))
    return list(range(n_layers))


def spec_unit_size(spec: FeaturizerSpec) -> int:
    """Coordinates per unit, known without loading any weights: the manifest's block size
    for a BSF, 1 for Gemma Scope and for raw."""
    if spec.kind == "bsf":
        return int(load_manifest(spec.arg)["group_size"])
    return 1


def public_path(p) -> str:
    """A path that is safe to store in results: repo-relative inside the repo, else the
    file name only (no home directories or machine names in outputs)."""
    p = Path(p).expanduser()
    if not p.is_absolute():                   # relative paths are repo-relative (bsf.resolve_path)
        p = REPO_ROOT / p
    try:
        return str(p.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return p.name


# ---------------------------------------------------------------- interface
class Featurizer:
    name = kind = ""
    layer: int | None = None
    d_model = n_units = unit_size = 0
    sparse = True
    signed = True
    space: str | None = None                  # set by the spec opt space=
    describe = ""

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """[..., d] -> [..., n_units, unit_size]"""
        raise NotImplementedError

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """[..., n_units, unit_size] -> [..., d]"""
        raise NotImplementedError

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

    def preact(self, x: torch.Tensor) -> torch.Tensor:
        """[..., d] -> [..., n_units, unit_size]: the encoder output BEFORE the sparsity
        gate (TopK or threshold), in the units of `encode`. Where a unit is on, it equals
        the code; elsewhere it is what the unit would have written. Used for the dense
        pseudo-block controls of block_rank."""
        raise NotImplementedError

    @staticmethod
    def features(z: torch.Tensor, space: str) -> torch.Tensor:
        """unit_norm: ||z_g|| per unit, [..., n_units]; coords: flattened, [..., n_units * unit_size]."""
        if space == "unit_norm":
            return z.norm(dim=-1)
        if space == "coords":
            return z.reshape(*z.shape[:-2], z.shape[-2] * z.shape[-1])
        raise ValueError(f"space must be one of {SPACES}, got {space!r}")

    @property
    def default_space(self) -> str:
        return self.space or ("unit_norm" if self.sparse else "coords")

    @property
    def W_units(self) -> torch.Tensor:
        """[n_units, unit_size, d] decoder atoms."""
        raise NotImplementedError

    @property
    def bias(self) -> torch.Tensor:
        """[d] decoder bias: decode(z) = einsum(z, W_units) + bias."""
        raise NotImplementedError

    def free(self) -> None:
        pass


class BSFFeaturizer(Featurizer):
    kind = "bsf"

    def __init__(self, codec: BSFCodec, name: str = "bsf", desc: str = ""):
        self.codec, self.name = codec, name
        self.layer, self.d_model = codec.layer, codec.d_model
        self.n_units, self.unit_size = codec.n_blocks, codec.block_size
        self.sparse, self.signed = True, codec.variant != "relu_topk"
        self.variant = codec.variant
        self.describe = desc or f"{codec.variant} G={codec.n_blocks} S={codec.block_size}"

    def encode(self, x):
        return self.codec.encode(x)

    def decode(self, z):
        return self.codec.decode(z)

    @torch.no_grad()
    def preact(self, x):
        from .auxk import candidates              # the trainer's un-gated codes [N, G, S]
        c = self.codec
        x = torch.as_tensor(x).to(c.device, torch.float32)
        lead = x.shape[:-1]
        a = candidates(c.model, (x.reshape(-1, c.d_model) - c.mu) * c.scale)[0] / c.scale
        return a.reshape(*lead, c.n_blocks, c.block_size)

    @property
    def W_units(self):
        return self.codec.W_dec_blocks

    @property
    def bias(self):
        return self.codec.b_dec

    def free(self):
        self.codec.free()


class GemmaScopeFeaturizer(Featurizer):
    kind = "gemmascope"
    signed = False

    def __init__(self, sae, name: str = "gemmascope", layer: int | None = None):
        self.sae, self.name, self.layer = sae, name, layer
        self.d_model, self.n_units, self.unit_size = sae.d_model, sae.d_sae, 1
        l0 = getattr(sae, "average_l0", None)
        self.describe = f"Gemma Scope JumpReLU n={sae.d_sae}" + (f" average_l0={l0}" if l0 else "")

    def encode(self, x):
        return self.sae.encode(torch.as_tensor(x)).unsqueeze(-1)

    def decode(self, z):
        return self.sae.decode(z.squeeze(-1))

    @torch.no_grad()
    def preact(self, x):
        x = torch.as_tensor(x).to(self.sae.W_enc.device, torch.float32)
        return torch.relu(x @ self.sae.W_enc + self.sae.b_enc).unsqueeze(-1)   # before the threshold

    @property
    def W_units(self):
        if self.sae.W_dec is None:
            raise RuntimeError("loaded without the decoder; use need_decoder=True")
        return self.sae.W_dec.unsqueeze(1)

    @property
    def bias(self):
        if self.sae.b_dec is None:
            raise RuntimeError("loaded without the decoder; use need_decoder=True")
        return self.sae.b_dec

    def free(self):
        self.sae.free()


class RawFeaturizer(Featurizer):
    """The residual stream itself: every dimension is a unit. decode(encode(x)) == x exactly."""
    kind = "raw"
    sparse = False

    def __init__(self, d_model: int, name: str = "raw", layer: int | None = None, device="cpu"):
        self.name, self.layer, self.device = name, layer, device
        self.d_model, self.n_units, self.unit_size = int(d_model), int(d_model), 1
        self.describe = f"raw residual d={d_model}"

    def encode(self, x):
        return torch.as_tensor(x).to(self.device, torch.float32).unsqueeze(-1)

    def decode(self, z):
        return z.squeeze(-1)

    def preact(self, x):
        return self.encode(x)

    @property
    def W_units(self):
        return torch.eye(self.d_model, device=self.device).unsqueeze(1)

    @property
    def bias(self):
        return torch.zeros(self.d_model, device=self.device)


# ------------------------------------------------------------------ loading
def gemma_scope_opts(spec: FeaturizerSpec, cfg=None) -> dict:
    ext = getattr(getattr(cfg, "external", None), "gemma_scope", None) if cfg is not None else None
    o = {k: getattr(ext, k, None) for k in ("repo", "width", "l0_target", "variants", "local_dir")}
    for src, dst in (("variants", "variants"), ("dir", "local_dir"), ("l0", "l0_target"),
                     ("width", "width"), ("repo", "repo")):
        if src in spec.opts:
            o[dst] = spec.opts[src]
    if o.get("l0_target") is not None:
        o["l0_target"] = int(o["l0_target"])
    return o


def content_hash(path) -> str:
    """sha256 of a file's content. A Hugging Face cache entry is a link to a blob that is
    named by its sha256; that name is used instead of reading gigabytes again."""
    real = Path(path).resolve()
    if re.fullmatch(r"[0-9a-f]{64}", real.name):
        return real.name
    return sha256_file(real)


def featurizer_identity(spec: FeaturizerSpec, layers, cfg=None) -> list:
    """What a cached result of this featurizer depends on, as content hashes (JSON types):
    the weights actually loaded at each layer, not their file names or paths.

    bsf: the sha256 of every layer's weights file, from the manifest. gemmascope: the
    sha256 of the variants JSON (if any) and of each layer's params.npz. raw: nothing.
    """
    if spec.kind == "raw":
        return ["raw"]
    if spec.kind == "bsf":
        m = load_manifest(spec.arg, list(layers))
        return ["bsf"] + [m["layers"][l].get("sha256") or
                          sha256_file(Path(m["layers"][l].get("_abs_dir", m["layers"][l]["dir"]))
                                      / m["layers"][l]["weights"]) for l in layers]
    from .gemma_scope import resolve_params
    o = gemma_scope_opts(spec, cfg)
    out = ["gemmascope", content_hash(o["variants"]) if o.get("variants") else None]
    for l in layers:
        path, l0 = resolve_params(l, o)
        out.append([int(l0), content_hash(path)])
    return out


def load_featurizer(spec: FeaturizerSpec, layer: int, device: str = "cuda:0",
                    need_decoder: bool = True, verify: bool = True, cfg=None) -> Featurizer:
    if spec.kind == "raw":
        d = int(cfg.activations.d_model) if cfg is not None else 3584
        f = RawFeaturizer(d, spec.name, layer, device)
    elif spec.kind == "gemmascope":
        from .gemma_scope import load_layer
        sae = load_layer(layer, gemma_scope_opts(spec, cfg), device, encoder_only=not need_decoder)
        f = GemmaScopeFeaturizer(sae, spec.name, layer)
    elif spec.kind == "bsf":
        m = load_manifest(spec.arg, [layer])
        f = BSFFeaturizer(BSFCodec.load(m["layers"][layer], device, verify), spec.name, describe(m))
        f.layer = layer
    else:
        raise ValueError(f"unknown featurizer kind {spec.kind!r}")
    f.space = spec.opts.get("space")
    return f
