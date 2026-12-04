"""Gemma Scope JumpReLU SAE loader (the published baseline dictionary).

Provenance: adapted from the authors' earlier analysis code, with two additions:
`from_npz` and `load_layer` (local directory or Hugging Face download). The SAEs are those
of Lieberum et al. 2024 (Gemma Scope, arXiv:2408.05147).

Two traps, kept from the original:
  * 'canonical' resolves to the ~L0-100 bucket. We want L0 ~= 30, so the bucket is
    always chosen explicitly (variants JSON, or the one nearest `l0_target`).
  * Run the SAE in float32 even though Gemma runs in bf16.

The regex keeps `width_` INSIDE the capture group; otherwise group(2) is '131k' and
never equals 'width_131k'.

`huggingface_hub` is imported inside the functions that need the network.
"""
from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import torch

REPO = "google/gemma-scope-9b-pt-res"
_PAT = re.compile(r"^layer_(\d+)/(width_\w+)/average_l0_(\d+)/params\.npz$")
DEFAULTS = {"repo": REPO, "width": "width_131k", "l0_target": 30, "variants": None,
            "local_dir": None}


def nearest_l0(available: Iterable[int], l0_target: int) -> int:
    return min(sorted(available), key=lambda x: abs(x - int(l0_target)))


def resolve_variants(layers: Iterable[int], repo: str = REPO,
                     width: str = "width_131k", l0_target: int = 30) -> Dict[int, int]:
    """Per layer, pick the average_l0 bucket nearest the target. Never guess."""
    from huggingface_hub import list_repo_files
    files = list_repo_files(repo, repo_type="model")
    by_layer: Dict[int, list] = {}
    for f in files:
        m = _PAT.match(f)
        if m and m.group(2) == width:
            by_layer.setdefault(int(m.group(1)), []).append(int(m.group(3)))
    out = {}
    for l in layers:
        if l not in by_layer:
            raise RuntimeError(f"No {width} SAE found for layer {l} in {repo}")
        out[l] = nearest_l0(by_layer[l], l0_target)
    return out


class JumpReLUSAE:
    """params.npz keys: W_enc[3584,131072] W_dec[131072,3584]
    b_enc[131072] b_dec[3584] threshold[131072]

    Pass encoder_only=True to halve GPU memory when the decoder is not needed.
    """

    def __init__(self, W_enc, b_enc, threshold, W_dec=None, b_dec=None, device="cuda:0"):
        f = lambda x: None if x is None else torch.as_tensor(x, dtype=torch.float32, device=device)
        self.W_enc, self.b_enc, self.threshold = f(W_enc), f(b_enc), f(threshold)
        self.W_dec, self.b_dec = f(W_dec), f(b_dec)
        self.d_model, self.d_sae = self.W_enc.shape

    @classmethod
    def from_npz(cls, path, device: str = "cuda:0", encoder_only: bool = True) -> "JumpReLUSAE":
        z = np.load(path)
        return cls(z["W_enc"], z["b_enc"], z["threshold"],
                   None if encoder_only else z["W_dec"],
                   None if encoder_only else z["b_dec"], device)

    @classmethod
    def load(cls, layer: int, l0: int, repo: str = REPO, width: str = "width_131k",
             device: str = "cuda:0", encoder_only: bool = True) -> "JumpReLUSAE":
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(repo, f"layer_{layer}/{width}/average_l0_{l0}/params.npz")
        return cls.from_npz(p, device, encoder_only)

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., d] -> s: [..., d_sae]. Exact Gemma Scope inference form."""
        x = x.to(self.W_enc.device, torch.float32)
        pre = x @ self.W_enc + self.b_enc
        return (pre > self.threshold) * torch.relu(pre)

    @torch.no_grad()
    def decode(self, s: torch.Tensor) -> torch.Tensor:
        if self.W_dec is None:
            raise RuntimeError("loaded encoder_only=True; reload with encoder_only=False")
        return s @ self.W_dec + self.b_dec

    def free(self):
        for a in ("W_enc", "W_dec", "b_enc", "b_dec", "threshold"):
            setattr(self, a, None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def save_variants(mapping: Dict[int, int], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({str(k): v for k, v in sorted(mapping.items())}, indent=2))


def load_variants(path) -> Dict[int, int]:
    return {int(k): v for k, v in json.loads(Path(path).read_text()).items()}


def resolve_params(layer: int, opts: dict | None = None):
    """(path of params.npz, average_l0) for one layer. opts: repo, width, l0_target,
    variants (JSON path), local_dir.

    The average_l0 bucket comes from the variants JSON if given (so a rerun uses the
    same SAEs as the earlier analysis), else it is the bucket nearest l0_target: among
    the directories under local_dir, or in the repo listing. The file is
    <local_dir>/layer_<l>/<width>/average_l0_<n>/params.npz if local_dir is set, else
    the Hugging Face cache (downloaded if missing).
    """
    o = dict(DEFAULTS)
    o.update({k: v for k, v in (opts or {}).items() if v is not None})
    l0 = None
    if o["variants"]:
        var = load_variants(o["variants"])
        if layer not in var:
            raise RuntimeError(f"layer {layer} is not in the variants file ({sorted(var)})")
        l0 = int(var[layer])
    if o["local_dir"]:
        base = Path(o["local_dir"]) / f"layer_{layer}" / str(o["width"])
        if l0 is None:
            found = [int(d.name.rsplit("_", 1)[1]) for d in base.glob("average_l0_*")
                     if (d / "params.npz").exists()]
            if not found:
                raise FileNotFoundError(f"no average_l0_*/params.npz under layer_{layer}/{o['width']} "
                                        "in the local Gemma Scope directory")
            l0 = nearest_l0(found, o["l0_target"])
        return base / f"average_l0_{l0}" / "params.npz", int(l0)
    if l0 is None:
        l0 = resolve_variants([layer], o["repo"], o["width"], int(o["l0_target"]))[layer]
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(o["repo"], f"layer_{layer}/{o['width']}/average_l0_{l0}/params.npz")), int(l0)


def load_layer(layer: int, opts: dict | None = None, device: str = "cuda:0",
               encoder_only: bool = True) -> JumpReLUSAE:
    """One layer's SAE; which file is decided by `resolve_params`."""
    path, l0 = resolve_params(layer, opts)
    sae = JumpReLUSAE.from_npz(path, device, encoder_only)
    sae.average_l0 = l0
    return sae
