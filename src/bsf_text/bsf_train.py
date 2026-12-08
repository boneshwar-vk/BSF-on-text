"""Streaming BSF training on generic-text Gemma-2-9B resid_post (new; no hallusae analogue).

Gemma Scope SAEs came pre-trained; a BSF for Gemma-2-9B does not exist, so we train
one per layer. The vendored `bsf.train()` needs the whole (N, d) matrix in host RAM
as fp32 (1M tokens = 13 GiB at d=3584), so this module streams instead:

    text stream (FineWeb, never HaluEval/TriviaQA)
      -> packed [BOS] + 1023-token rows -> Gemma forward (eager attention)
      -> forward hooks on model.model.layers[l] (same convention as model.py)
      -> drop BOS / pad positions -> per-layer shuffle buffer (bf16, host RAM)
      -> (x - mu_l) * s_l -> model.loss(x, target) -> Adam -> normalize_decoder()

Only `model.loss` and `model.normalize_decoder` from the vendored library are used,
exactly as upstream train.py does (OneCycle warm-up + cosine, Adam, snr denoising).
Optional, off by default: a linear warm-up + cosine schedule (`schedule: cosine`), exact
per-step dead-block tracking (`dead_track: exact`) and the AuxK loss (`auxk`, auxk.py).

Several layers share one Gemma forward (`layers_per_pass`); the forward is cut off
after the deepest hooked layer. mu_l and s_l are estimated once, on the first
`norm_tokens` tokens of the stream, then frozen. A held-out slice (the first
`eval_tokens` of the stream) is never trained on and gives nMSE / L0 / dead blocks.
"""
from __future__ import annotations
import contextlib
import json
import math
import re
import time
from pathlib import Path
from typing import Dict, Iterator, List

import torch

from .auxk import auxk_options, topk_loss
from .bsf import (build_bsf, save_checkpoint, sha256_file, update_manifest, variant_name,
                  with_opt_defaults,
                  BSF_COMMIT, BSF_UPSTREAM, HOOK, TOPK_VARIANTS, _atomic_write_json)
from .config import REPO_ROOT

N_LAYERS = 42
PAPER = list(range(23, 36))
# Substrings that identify the evaluation corpora. Training a dictionary on them
# would leak task structure (and labels, via the generations) into the features.
# Compared after stripping everything but [a-z0-9], so "trivia_qa", "TriviaQA",
# "mandarjoshi/trivia_qa" and "pminervini/HaluEval" all match.
FORBIDDEN = ("halueval", "triviaqa", "truthfulqa")


# --------------------------------------------------------------- guards
def assert_generic_dataset(*names) -> None:
    """Hard stop if the training corpus is (or mentions) an evaluation dataset."""
    for n in names:
        if n is None:
            continue
        flat = re.sub(r"[^a-z0-9]", "", str(n).lower())
        for bad in FORBIDDEN:
            if bad in flat:
                raise AssertionError(
                    f"BSF training corpus {n!r} looks like an EVALUATION dataset ({bad}). "
                    "Train on generic text only (e.g. HuggingFaceFW/fineweb sample-10BT).")


# --------------------------------------------------------------- layers
def resolve_layers(spec, n_layers: int = N_LAYERS, original_zone=None) -> List[int]:
    """'all' | 'paper' | 'original_zone' | 'stride4+paper' | 'smoke' | '23-35,40' | [ints]."""
    if isinstance(spec, (list, tuple)):
        out = [int(x) for x in spec]
    else:
        s = str(spec).strip()
        if s == "all":
            out = list(range(n_layers))
        elif s == "paper":
            out = PAPER
        elif s == "original_zone":
            if original_zone is None:
                raise FileNotFoundError("--layers original_zone needs <hallusae_root>/results/stage1.json")
            out = list(range(int(original_zone[0]), int(original_zone[1]) + 1))
        elif s == "stride4+paper":
            out = sorted(set(range(0, n_layers, 4)) | set(PAPER))
        elif s == "smoke":
            out = [23, 30, 35]
        else:
            out = []
            for part in s.split(","):
                part = part.strip()
                if not part:
                    continue
                if "-" in part:
                    a, b = part.split("-")
                    out.extend(range(int(a), int(b) + 1))
                else:
                    out.append(int(part))
    out = sorted(set(out))
    bad = [l for l in out if not 0 <= l < n_layers]
    if bad or not out:
        raise ValueError(f"layer spec {spec!r} -> {out}: must be non-empty and within 0..{n_layers - 1}")
    return out


# --------------------------------------------------------------- text
def text_stream(tcfg) -> Iterator[str]:
    """Streamed generic text. Network + `datasets` required (not available offline)."""
    assert_generic_dataset(tcfg.dataset, getattr(tcfg, "dataset_config", None))
    from datasets import load_dataset
    ds = load_dataset(tcfg.dataset, getattr(tcfg, "dataset_config", None),
                      split=getattr(tcfg, "split", "train"), streaming=True)
    field = getattr(tcfg, "text_field", "text")
    for ex in ds:
        t = ex.get(field)
        if t:
            yield t


def packed_rows(tok, texts: Iterator[str], ctx: int) -> Iterator[torch.Tensor]:
    """Concatenate documents (EOS-separated) and cut [BOS] + (ctx-1)-token rows.

    No padding is ever produced. Position 0 is always BOS and is dropped later.
    """
    body = ctx - 1
    buf: List[int] = []
    for t in texts:
        buf.extend(tok(t, add_special_tokens=False)["input_ids"])
        buf.append(tok.eos_token_id)
        while len(buf) >= body:
            row, buf = buf[:body], buf[body:]
            yield torch.tensor([tok.bos_token_id] + row, dtype=torch.long)


def valid_mask(ids: torch.Tensor, bos_id: int | None, pad_id: int | None) -> torch.Tensor:
    """[B, T] -> bool mask. Drops position 0 and any BOS / pad token.

    Gemma-2's BOS residual has a massive norm; left in, it dominates mu, s and the MSE.
    """
    m = torch.ones_like(ids, dtype=torch.bool)
    m[:, 0] = False
    for t in (bos_id, pad_id):
        if t is not None:
            m &= ids != t
    return m


class _StopForward(Exception):
    pass


@torch.no_grad()
def harvest(model, ids: torch.Tensor, layers: List[int]) -> Dict[int, torch.Tensor]:
    """Raw resid_post at `layers`: forward hooks on model.model.layers[l], as model.py.

    NOT `hidden_states` (its last entry is the final-RMSNormed state). The forward
    is aborted after the deepest requested layer: nothing after it is needed.
    """
    blocks = model.model.layers
    last = max(layers)
    buf: Dict[int, torch.Tensor] = {}
    handles = []
    for l in layers:
        def hook(mod, inp, outp, l=l):                    # decoder layers may return tuples
            buf[l] = outp[0] if isinstance(outp, tuple) else outp
            if l == last:
                raise _StopForward
        handles.append(blocks[l].register_forward_hook(hook))
    try:
        model(ids, use_cache=False)
    except _StopForward:
        pass
    finally:
        for h in handles:
            h.remove()
    return buf


# --------------------------------------------------------------- buffers
class ShuffleBuffer:
    """Fixed-capacity host buffer; each stored token is served exactly once.

    Fill to capacity, then serve a random half (random order); the served slots are
    the next ones to refill. Tokens from one document end up spread over many batches.
    """

    def __init__(self, capacity: int, d: int, dtype=torch.bfloat16, seed: int = 0):
        self.data = torch.empty(capacity, d, dtype=dtype)
        self.cap = capacity
        self.n = 0
        self.free: torch.Tensor | None = None
        self.fpos = 0
        self.order: torch.Tensor | None = None
        self.pos = 0
        self.carry: List[torch.Tensor] = []
        self.gen = torch.Generator().manual_seed(seed)

    def wants(self) -> int:
        if self.n < self.cap:
            return self.cap - self.n
        return 0 if self.free is None else len(self.free) - self.fpos

    def _put(self, x: torch.Tensor) -> torch.Tensor:
        if self.n < self.cap:
            k = min(len(x), self.cap - self.n)
            self.data[self.n:self.n + k] = x[:k]
            self.n += k
            return x[k:]
        if self.free is not None:
            k = min(len(x), len(self.free) - self.fpos)
            self.data[self.free[self.fpos:self.fpos + k]] = x[:k]
            self.fpos += k
            if self.fpos == len(self.free):
                self.free = None
            return x[k:]
        return x

    def add(self, x: torch.Tensor) -> None:
        x = x.to(self.data.dtype).cpu()
        rest = self._drain_carry()
        if rest:
            self.carry.append(x)
            return
        x = self._put(x)
        if len(x):
            self.carry.append(x)

    def _drain_carry(self) -> bool:
        while self.carry and self.wants() > 0:
            r = self._put(self.carry.pop(0))
            if len(r):
                self.carry.insert(0, r)
        return bool(self.carry)

    def batch(self, bs: int) -> torch.Tensor:
        self._drain_carry()
        if self.wants() > 0:
            raise RuntimeError("buffer not full; add more activations first")
        if self.order is None:
            half = max(bs, (self.cap // 2) // bs * bs)
            self.order = torch.randperm(self.cap, generator=self.gen)[:half]
            self.pos = 0
        idx = self.order[self.pos:self.pos + bs]
        self.pos += bs
        out = self.data[idx]
        if self.pos >= len(self.order):              # half served: those slots refill next
            self.free, self.fpos, self.order = self.order, 0, None
        return out


def norm_stats(x: torch.Tensor, chunk: int = 65536):
    """mu = E[x]; s = sqrt(d / E||x - mu||^2), so E||(x - mu) s||^2 = d."""
    n, d = x.shape
    s1 = torch.zeros(d, dtype=torch.float64)
    s2 = torch.zeros((), dtype=torch.float64)
    for i in range(0, n, chunk):
        c = x[i:i + chunk].double()
        s1 += c.sum(0)
        s2 += (c * c).sum()
    mu = s1 / n
    var = s2 / n - (mu * mu).sum()                    # E||x - mu||^2
    return mu.float(), float(math.sqrt(d / max(float(var), 1e-12)))


# --------------------------------------------------------------- per layer
@torch.no_grad()
def evaluate(model, mu, scale, x_raw: torch.Tensor, device, bs: int = 4096) -> dict:
    """Held-out metrics in raw units. nMSE = FVU = sum||x - x_hat||^2 / sum||x - mean(x)||^2."""
    was = model.training
    model.eval()
    G = model.n_groups
    ever = torch.zeros(G, dtype=torch.bool, device=device)
    se = tot_l0 = tot_coords = xn_norm = 0.0
    n = 0
    xm = x_raw.double().mean(0).to(device)
    ss_tot = 0.0
    for i in range(0, len(x_raw), bs):
        x = x_raw[i:i + bs].to(device, torch.float32)
        xn = (x - mu) * scale
        x_hat_n, z = model(xn)
        xn_norm += float(xn.norm(dim=-1).double().sum())
        x_hat = x_hat_n / scale + mu
        se += float((x - x_hat).double().pow(2).sum())
        ss_tot += float((x.double() - xm).pow(2).sum())
        act = z.norm(dim=-1) > 0
        ever |= act.any(0)
        tot_l0 += float(act.sum())
        tot_coords += float((z != 0).sum())
        n += len(x)
    model.train(was)
    return {"nmse": se / max(ss_tot, 1e-12), "fve": 1 - se / max(ss_tot, 1e-12),
            "mse_raw": se / (n * x_raw.shape[1]), "l0_blocks": tot_l0 / n,
            "l0_coords": tot_coords / n, "dead_frac": float((~ever).float().mean()),
            "n_tokens": n,
            # E||x_n|| / sqrt(d). We normalise E||x_n||^2 = d, the BSF paper E||x|| = sqrt(d);
            # this ratio says how far apart the two conventions are on this layer.
            "xn_mean_norm_over_sqrt_d": xn_norm / n / math.sqrt(x_raw.shape[1])}


SCHEDULES = ("onecycle", "cosine")
DEAD_TRACK = ("sampled", "exact")


def cosine_lr(s: int, lr: float, lr_end: float, warmup_steps: int, total_steps: int) -> float:
    """Linear warm-up to `lr`, then cosine to `lr_end`. s is the 0-based step index.

    W = min(warmup_steps, T // 2):  lr(s) = lr * (s + 1) / W for s < W, so lr(W-1) = lr(W) = lr,
    and lr(T-1) = lr_end.
    """
    T = int(total_steps)
    W = min(int(warmup_steps), T // 2)
    s = min(int(s), T - 1)
    if s < W:
        return lr * (s + 1) / W
    return lr_end + 0.5 * (lr - lr_end) * (1 + math.cos(math.pi * (s - W) / max(1, T - 1 - W)))


def make_scheduler(opt, tcfg, total_steps: int, lr: float):
    """schedule: onecycle (default, the old behaviour) | cosine (linear warm-up + cosine)."""
    schedule = str(getattr(tcfg, "schedule", "onecycle"))
    if schedule == "onecycle":
        # OneCycleLR divides by zero if warm-up rounds to < 1 step (tiny/debug runs
        # only; at the default 48.8k steps this floor never binds).
        pct = min(0.5, max(float(tcfg.warmup), 2.0 / total_steps))
        return torch.optim.lr_scheduler.OneCycleLR(               # = upstream train.py:44-46
            opt, max_lr=lr, total_steps=total_steps,
            pct_start=pct, anneal_strategy="cos", div_factor=25,
            final_div_factor=1e4)
    if schedule == "cosine":
        lr_end = float(getattr(tcfg, "lr_end", 1e-5))
        warm = int(getattr(tcfg, "warmup_steps", 2000))
        return torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: cosine_lr(s, lr, lr_end, warm, total_steps) / lr)
    raise ValueError(f"bsf.train.schedule must be one of {SCHEDULES}, got {schedule!r}")


def train_opts(bcfg, tcfg) -> dict:
    """The resolved optimisation settings of a run (JSON types only).

    Stored in the checkpoint, eval.json and the manifest, so two runs that differ only
    in recipe or AuxK cannot be mixed up or resumed into each other.
    """
    ax = auxk_options(bcfg, tcfg)
    track = "exact" if ax["enabled"] else str(getattr(tcfg, "dead_track", "sampled"))
    if track not in DEAD_TRACK:
        raise ValueError(f"bsf.train.dead_track must be one of {DEAD_TRACK}, got {track!r}")
    bs = getattr(tcfg, "batch_size", None)
    # Keys added after the first release are written only when they differ from the value
    # that reproduces it, so a default run is accepted by an earlier release too
    # (bsf.with_opt_defaults fills them in for comparisons).
    if ax["batch_frac"] == 1.0:
        ax = {k: v for k, v in ax.items() if k != "batch_frac"}
    later = {}
    if getattr(tcfg, "all_dead_from_step", None) is not None:
        later["all_dead_from_step"] = int(tcfg.all_dead_from_step)
    return {"lr": float(tcfg.lr), "batch_size": None if bs is None else int(bs),
            "schedule": str(getattr(tcfg, "schedule", "onecycle")),
            "warmup": float(getattr(tcfg, "warmup", 0.05)),
            "lr_end": float(getattr(tcfg, "lr_end", 1e-5)),
            "warmup_steps": int(getattr(tcfg, "warmup_steps", 2000)),
            "snr": float(getattr(tcfg, "snr", 0.0)), "dead_track": track,
            "dead_window_tokens": int(getattr(tcfg, "dead_window_tokens", 10_000_000)),
            # global: the old behaviour, initialisation drawn from the run's RNG in layer
            # order. per_layer: drawn from (seed, layer), set when --seed is given.
            "init_seed": "per_layer" if bool(getattr(tcfg, "seed_per_layer", False)) else "global",
            "auxk": ax, **later}


def make_trainer(layer: int, cfg, tcfg, d: int, total_steps: int, device: str):
    """A LayerTrainer whose initialisation, with bsf.train.seed_per_layer, depends on
    (cfg.seed, layer) only: not on which other layers share the run, and not on whether
    earlier layers were skipped or resumed. The global RNG is left as it was. Without the
    flag this is the old behaviour (the initialisation takes what the global RNG gives)."""
    if not bool(getattr(tcfg, "seed_per_layer", False)):
        return LayerTrainer(layer, cfg.bsf, tcfg, d, total_steps, device)
    state = torch.get_rng_state()
    torch.manual_seed(int(cfg.seed) * 1_000_003 + int(layer))
    try:
        return LayerTrainer(layer, cfg.bsf, tcfg, d, total_steps, device)
    finally:
        torch.set_rng_state(state)


# What a checkpoint written before train_opts existed was trained with.
_OLD_OPTS = {"schedule": "onecycle", "dead_track": "sampled", "auxk_enabled": False}


class LayerTrainer:
    """One layer's BSF + Adam + LR schedule + dead-block tracking (+ AuxK) + checkpoints."""

    def __init__(self, layer: int, bcfg, tcfg, d: int, total_steps: int, device: str):
        self.layer = layer
        self.device = device
        self.variant = variant_name(bcfg.variant)
        extra = vars(bcfg.group_lasso) if hasattr(bcfg, "group_lasso") else {}
        self.model, self.kwargs = build_bsf(self.variant, d, bcfg.n_groups, bcfg.group_size,
                                            bcfg.l0, extra)
        self.model.to(device).train()
        self.lr = float(tcfg.lr)
        self.snr = float(getattr(tcfg, "snr", 0.0))
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.total_steps = max(4, int(total_steps))
        self.sched = make_scheduler(self.opt, tcfg, self.total_steps, self.lr)
        self.train_opts = train_opts(bcfg, tcfg)
        self.auxk = self.train_opts["auxk"]
        # sampled: the old check, every 10 steps. exact: every step, from the training
        # forward itself (TopK variants only; always on with AuxK).
        self.dead_track = self.train_opts["dead_track"]
        if self.dead_track == "exact" and self.variant not in TOPK_VARIANTS:
            raise ValueError(f"dead_track=exact / AuxK need a TopK variant {TOPK_VARIANTS}, "
                             f"got {self.variant!r}")
        self.mu: torch.Tensor | None = None
        self.scale: float | None = None
        self.step = 0
        self.tokens = 0
        self.last_fire = torch.zeros(self.model.n_groups, dtype=torch.long, device=device)
        self.dead_window = int(getattr(tcfg, "dead_window_tokens", 10_000_000))
        # memory check only: from this step on (1-based) every block counts as dead
        self.all_dead_from = self.train_opts.get("all_dead_from_step")

    def set_norm(self, mu: torch.Tensor, scale: float) -> None:
        self.mu, self.scale = mu.to(self.device, torch.float32), float(scale)

    def train_step(self, xb_raw: torch.Tensor) -> dict:
        x = xb_raw.to(self.device, non_blocking=True).float()
        xn = (x - self.mu) * self.scale
        xin = xn if self.snr <= 0 else xn + self.snr * xn.std() * torch.randn_like(xn)
        if self.dead_track == "exact":
            return self._step_exact(xin, xn)
        loss, info = self.model.loss(xin, target=xn)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.sched.step()
        self.model.normalize_decoder()
        self.step += 1
        self.tokens += len(x)
        if self.step % 10 == 0:                         # dead-block bookkeeping, sampled
            with torch.no_grad():
                self.model.eval()                       # GroupLasso: eval() = no buffer updates
                fired = (self.model.encode(xin).norm(dim=-1) > 0).any(0)
                self.model.train()
            self.last_fire[fired] = self.tokens
        info = dict(info)
        info["loss"] = float(loss.detach())
        return info

    def _step_exact(self, xin: torch.Tensor, xn: torch.Tensor) -> dict:
        """Same update as train_step, with the fired blocks read from the training
        forward on every step and, if enabled, the AuxK term added to the loss."""
        ax = self.auxk
        dead = self.dead_mask()
        recon, aux, fired, n_aux = topk_loss(
            self.model, xin, xn, dead if ax["enabled"] else None,
            ax["k"] if ax["enabled"] else 0, ax["select"], ax.get("batch_frac", 1.0))
        loss = recon + ax["alpha"] * aux if n_aux else recon
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.sched.step()
        self.model.normalize_decoder()
        self.step += 1
        self.tokens += len(xn)
        self.last_fire[fired] = self.tokens
        return {"recon": float(recon.detach()), "aux": float(aux.detach()), "n_aux": int(n_aux),
                "n_dead": int(dead.sum()), "loss": float(loss.detach())}

    def dead_mask(self) -> torch.Tensor:
        """[G] bool: no activation in the last dead_window tokens. Nothing is dead before
        the first window has passed (as in Gao et al.); dead_frac() keeps its old rule."""
        if self.forced_dead():
            return torch.ones_like(self.last_fire, dtype=torch.bool)
        return (self.tokens - self.last_fire) > self.dead_window

    def forced_dead(self) -> bool:
        """Memory check (all_dead_from_step): is the step about to be taken one on which
        every block counts as dead?"""
        return self.all_dead_from is not None and self.step + 1 >= self.all_dead_from

    def dead_frac(self) -> float:
        """Blocks with no activation in the last dead_window tokens (sampled every 10 steps,
        or every step with dead_track=exact)."""
        if self.tokens < self.dead_window:
            return float((self.last_fire == 0).float().mean())
        return float(((self.tokens - self.last_fire) > self.dead_window).float().mean())

    # -- checkpoints ---------------------------------------------------
    def state(self, extra: dict) -> dict:
        return {"model": self.model.state_dict(), "opt": self.opt.state_dict(),
                "sched": self.sched.state_dict(), "step": self.step, "tokens": self.tokens,
                "mu": self.mu.cpu() if self.mu is not None else None, "scale": self.scale,
                "last_fire": self.last_fire.cpu(), "kwargs": self.kwargs,
                "variant": self.variant, "total_steps": self.total_steps,
                "train_opts": self.train_opts, **extra}

    def save_ckpt(self, path: Path, extra: dict) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save(self.state(extra), tmp)
        tmp.replace(path)

    def load_ckpt(self, path: Path) -> dict:
        st = torch.load(path, map_location=self.device, weights_only=False)
        if st["kwargs"] != self.kwargs or st["variant"] != self.variant:
            raise RuntimeError(f"{path}: checkpoint is {st['variant']} {st['kwargs']}, "
                               f"config is {self.variant} {self.kwargs}. Use --overwrite.")
        if st["total_steps"] != self.total_steps:
            raise RuntimeError(f"{path}: total_steps {st['total_steps']} != {self.total_steps} "
                               "(token budget changed). Use --overwrite.")
        mine = self.train_opts
        if "train_opts" in st:
            theirs, ours = with_opt_defaults(st["train_opts"]), with_opt_defaults(mine)
        else:                                   # written before train_opts existed
            theirs = _OLD_OPTS
            ours = {"schedule": mine["schedule"], "dead_track": mine["dead_track"],
                    "auxk_enabled": mine["auxk"]["enabled"]}
        if theirs != ours:
            diff = {k: (theirs.get(k), ours.get(k)) for k in set(theirs) | set(ours)
                    if theirs.get(k) != ours.get(k)}
            raise RuntimeError(f"{path}: checkpoint was trained with different options "
                               f"(checkpoint, config): {diff}. Use --overwrite.")
        self.model.load_state_dict(st["model"])
        self.opt.load_state_dict(st["opt"])
        self.sched.load_state_dict(st["sched"])
        self.step, self.tokens = st["step"], st["tokens"]
        self.set_norm(st["mu"], st["scale"])
        self.last_fire = st["last_fire"].to(self.device)
        return st


GIB = 2 ** 30                      # nvidia-smi shows MiB; MiB / 1024 = GiB
# what PyTorch raises when a GPU allocation fails (the name moved between versions)
OOM_ERRORS = tuple({getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError),
                    torch.cuda.OutOfMemoryError})


def _same_card(a, b) -> bool:
    """True if two devices are one card: "cuda" is the current device, usually cuda:0."""
    a, b = torch.device(a), torch.device(b)
    if a.type != b.type:
        return False
    if a.type != "cuda":
        return True
    cur = torch.cuda.current_device() if torch.cuda.is_available() else 0
    return (cur if a.index is None else a.index) == (cur if b.index is None else b.index)


def gpu_peaks(device, gemma_device=None) -> dict:
    """Peak GPU memory of this PROCESS since it started, in GiB (bytes / 2**30, the unit
    nvidia-smi shows as MiB / 1024).

    {"gpu_alloc_gib": tensors, "gpu_reserved_gib": what the allocator holds, the figure to
    compare with the card} for the training device. If Gemma sits on another GPU
    (--train-device), its two peaks follow as "gemma_gpu_alloc_gib" and
    "gemma_gpu_reserved_gib"; otherwise Gemma is included in the first two. {} for a CPU
    training device. Reading the counters changes nothing in the run."""
    if not torch.cuda.is_available():
        return {}
    out = {}
    for prefix, d in (("", device), ("gemma_", gemma_device)):
        if d is None:
            continue
        dev = torch.device(d)
        if dev.type != "cuda" or (prefix and _same_card(dev, device)):
            continue
        out[f"{prefix}gpu_alloc_gib"] = torch.cuda.max_memory_allocated(dev) / GIB
        out[f"{prefix}gpu_reserved_gib"] = torch.cuda.max_memory_reserved(dev) / GIB
    return out


def _peaks_text(pk: dict) -> str:
    if "gpu_alloc_gib" not in pk:
        return ""
    s = (f"  peak GPU memory {pk['gpu_alloc_gib']:.1f} GiB allocated, "
         f"{pk['gpu_reserved_gib']:.1f} GiB reserved")
    if "gemma_gpu_reserved_gib" in pk:
        s += (f" on the training device; Gemma's device {pk['gemma_gpu_alloc_gib']:.1f} / "
              f"{pk['gemma_gpu_reserved_gib']:.1f} GiB")
    return s


# --------------------------------------------------------------- Gemma trimming
def _module_device(mod):
    p = next(mod.parameters(), None)
    return None if p is None else p.device


def trim_plan(model, deepest: int) -> list:
    """[(name, module)] that a forward cut after layer `deepest` never runs: the decoder
    layers above it and the final norm. The embedding and the tied lm_head stay."""
    blocks = model.model.layers
    out = [(f"layers.{i}", blocks[i]) for i in range(int(deepest) + 1, len(blocks))]
    norm = getattr(model.model, "norm", None)
    if isinstance(norm, torch.nn.Module):
        out.append(("norm", norm))
    return out


@contextlib.contextmanager
def trimmed_gemma(model, deepest: int, park="cpu"):
    """While the block runs, the parts of Gemma above layer `deepest` sit on `park`.

    `harvest` stops the forward after the deepest hooked layer, so these modules are
    never called while a group trains: moving them changes no number. They are moved
    back when the block ends, also after an exception. Yields
    {"gemma_trimmed_layers": n, "gemma_trimmed_gib": parameter GiB moved off the device}.

    Refuses a model that accelerate has spread over several devices (hf_device_map with
    more than one entry value): its hooks would move tensors back and forth.
    """
    devmap = getattr(model, "hf_device_map", None)
    if devmap and len({str(v) for v in devmap.values()}) > 1:
        raise RuntimeError("--trim-gemma needs Gemma on one device, but hf_device_map has "
                           f"{sorted({str(v) for v in devmap.values()})}. Load it with "
                           "device_map={'': 0} (model.load_gemma does), or drop --trim-gemma.")
    hooked = [n for n, mod in trim_plan(model, deepest) if hasattr(mod, "_hf_hook")]
    if hooked:
        raise RuntimeError(f"--trim-gemma: {hooked[:3]} carry accelerate hooks, which move "
                           "tensors between devices on every call. Drop --trim-gemma.")
    moved = []                                            # (module, the device it came from)
    info = {"gemma_trimmed_layers": 0, "gemma_trimmed_gib": 0.0}
    try:
        for name, mod in trim_plan(model, deepest):
            home = _module_device(mod)
            if home is None:
                continue
            moved.append((mod, home))
            mod.to(park)
            info["gemma_trimmed_layers"] += name.startswith("layers.")
            info["gemma_trimmed_gib"] += sum(p.numel() * p.element_size() for p in mod.parameters()) / GIB
        if torch.cuda.is_available():
            torch.cuda.empty_cache()                      # give the blocks back to the card
        yield info
    finally:
        failed = None                  # try every module: one failure must not strand the rest
        for mod, home in moved:
            try:
                mod.to(home)
            except Exception as ex:
                failed = failed or ex
        if failed is not None:
            raise failed


# --------------------------------------------------------------- layout
def layer_dir(run_dir: Path, layer: int) -> Path:
    return Path(run_dir) / f"layer_{layer:02d}"


def is_done(run_dir: Path, layer: int) -> bool:
    d = layer_dir(run_dir, layer)
    if not (d / "eval.json").exists() or not (d / "bsf_config.json").exists():
        return False
    conf = json.loads((d / "bsf_config.json").read_text())
    return (d / conf["weights"]).exists()


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def manifest_meta(cfg, run_name: str, tcfg, tokens_per_layer: int) -> dict:
    b = cfg.bsf
    v = variant_name(b.variant)
    return {
        "run_name": run_name, "model": cfg.model.name, "hook": HOOK,
        "d_model": int(cfg.activations.d_model), "variant": v,
        "n_groups": int(b.n_groups), "group_size": int(b.group_size), "l0": int(b.l0),
        "sparsity": ({"type": "topk_blocks", "k": int(b.l0)} if v in TOPK_VARIANTS
                     else {"type": "block_jumprelu_target_l0", "target_l0": int(b.l0)}),
        "normalisation": "x_n=(x-mu_l)*s_l, s_l=sqrt(d/E||x-mu_l||^2); codes stored/returned in raw units",
        "train_data": {"dataset": tcfg.dataset, "config": getattr(tcfg, "dataset_config", None),
                       "split": getattr(tcfg, "split", "train"), "ctx": int(tcfg.ctx),
                       "drop_bos": True, "packed": True, "tokens_per_layer": int(tokens_per_layer)},
        "bsf_lib": {"upstream": BSF_UPSTREAM, "commit": BSF_COMMIT,
                    "vendored": "src/bsf_text/_vendor/bsf"},
        # the seed changes the initialisation and the shuffle order, not the text stream
        "seed": int(cfg.seed), "train_opts": train_opts(b, tcfg),
    }


def finalize_layer(trainer: LayerTrainer, run_dir: Path, ev: dict, cfg, run_name: str,
                   tcfg, tokens_per_layer: int, manifest_path,
                   rows_consumed: int | None = None, eval_rows: int | None = None,
                   peaks: dict | None = None) -> dict:
    d = layer_dir(run_dir, trainer.layer)
    meta = {"layer": trainer.layer, "tokens_trained": trainer.tokens, "steps": trainer.step,
            "dataset": tcfg.dataset, "dataset_config": getattr(tcfg, "dataset_config", None),
            "run_name": run_name}
    wfile = save_checkpoint(d, trainer.model, trainer.variant, trainer.kwargs, trainer.mu,
                            trainer.scale, meta)
    ev = dict(ev, layer=trainer.layer, tokens_trained=trainer.tokens,
              dead_frac_train_window=trainer.dead_frac(), mu_norm=float(trainer.mu.norm()),
              scale=trainer.scale, train_opts=trainer.train_opts, seed=int(cfg.seed),
              rows_consumed=rows_consumed, eval_rows=eval_rows, dead_track=trainer.dead_track,
              dead_frac_def="held-out slice, never fired",
              dead_frac_train_window_def=("no activation in the last dead_window_tokens of "
                                          "training; checked every 10 steps (sampled) or "
                                          "every step (exact)"),
              **(peaks or {}))                 # gpu_alloc_gib, gpu_reserved_gib (GPU runs only)
    _atomic_write_json(d / "eval.json", ev)
    entry = {"dir": _rel(d), "weights": wfile.name, "sha256": sha256_file(wfile),
             "tokens": trainer.tokens, "nmse": ev["nmse"], "l0_blocks": ev["l0_blocks"],
             "l0_coords": ev["l0_coords"], "dead_frac": ev["dead_frac"], "scale": trainer.scale,
             # Rows of the text stream this layer's run pulled: the held-out slice first
             # (eval_rows), then rows_consumed training rows, counted across resumes
             # (each resume refills the shuffle buffer from fresh rows). evaltext uses
             # the sum to place held-out evaluation text after everything seen here.
             "rows_consumed": rows_consumed, "eval_rows": eval_rows}
    update_manifest(manifest_path, manifest_meta(cfg, run_name, tcfg, tokens_per_layer),
                    trainer.layer, entry)
    ck = d / "ckpt.pt"
    if ck.exists() and not bool(getattr(tcfg, "keep_ckpt", False)):
        ck.unlink()
    return entry


# --------------------------------------------------------------- group loop
def train_group(gemma, layers: List[int], cfg, tcfg, run_dir: Path, run_name: str,
                tokens_per_layer: int, manifest_path, resume: bool = True,
                max_steps: int | None = None) -> None:
    """Train the BSFs for `layers` concurrently off one Gemma token stream.

    The dictionaries, their optimisers, the evaluation and the checkpoints live on
    `bsf.train.device` (--train-device); Gemma stays where it was loaded; the shuffle
    buffers and the held-out slice are in host RAM. With `bsf.train.trim_gemma`
    (--trim-gemma) the parts of Gemma above the deepest layer of the group are parked on
    the CPU while the group trains (trimmed_gemma): no number changes.
    """
    if not bool(getattr(tcfg, "trim_gemma", False)):
        return _train_group(gemma, layers, cfg, tcfg, run_dir, run_name, tokens_per_layer,
                            manifest_path, resume, max_steps, {})
    with trimmed_gemma(gemma.model, max(layers)) as trim:
        print(f"  --trim-gemma: {trim['gemma_trimmed_layers']} layers above layer {max(layers)} "
              f"and the final norm are on the CPU while this group trains "
              f"({trim['gemma_trimmed_gib']:.1f} GiB of parameters)")
        return _train_group(gemma, layers, cfg, tcfg, run_dir, run_name, tokens_per_layer,
                            manifest_path, resume, max_steps, trim)


def _train_group(gemma, layers: List[int], cfg, tcfg, run_dir: Path, run_name: str,
                 tokens_per_layer: int, manifest_path, resume: bool, max_steps: int | None,
                 trim: dict) -> None:
    assert_generic_dataset(tcfg.dataset, getattr(tcfg, "dataset_config", None))
    dev = str(getattr(tcfg, "device", "cuda:0"))
    peaks = lambda: {**gpu_peaks(dev, gemma.device), **trim}
    bs = int(tcfg.batch_size)
    ctx = int(tcfg.ctx)
    d = int(cfg.activations.d_model)
    total = max(1, tokens_per_layer // bs)
    tok = gemma.tok
    bos, pad = tok.bos_token_id, tok.pad_token_id
    for l in layers:
        layer_dir(run_dir, l).mkdir(parents=True, exist_ok=True)

    cap = int(tcfg.buffer_tokens)
    if cap < 2 * bs:
        raise ValueError(f"buffer_tokens={cap} must be >= 2 * batch_size={bs}")
    # bf16 -> bf16 is lossless; Gemma runs in bf16 (fp16 would also round-trip, but
    # has a 65504 ceiling that outlier residual dims can approach).
    bdtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
              "float32": torch.float32}[str(getattr(tcfg, "buffer_dtype", "bfloat16"))]
    trainers = {l: make_trainer(l, cfg, tcfg, d, total, dev) for l in layers}
    rows = packed_rows(tok, text_stream(tcfg), ctx)
    spf = int(tcfg.seqs_per_forward)

    def forward(n_rows: int):
        batch = [next(rows) for _ in range(n_rows)]
        ids = torch.stack(batch).to(gemma.device)
        acts = harvest(gemma.model, ids, layers)
        m = valid_mask(ids, bos, pad)
        return {l: acts[l][m] for l in layers}, n_rows

    # 1. held-out slice: the FIRST eval_tokens of the stream, never trained on.
    eval_rows = max(1, math.ceil(int(tcfg.eval_tokens) / (ctx - 1)))
    hold: Dict[int, list] = {l: [] for l in layers}
    got = 0
    while got < eval_rows:
        n = min(spf, eval_rows - got)
        a, _ = forward(n)
        for l in layers:
            hold[l].append(a[l].to(bdtype).cpu())
        got += n
    holdout = {l: torch.cat(v) for l, v in hold.items()}
    print(f"  held-out slice: {len(holdout[layers[0]]):,} tokens/layer")

    # 2. resume: restore trainers and skip the rows already consumed (tokenise only).
    consumed = 0
    ck = {l: layer_dir(run_dir, l) / "ckpt.pt" for l in layers}
    if resume and all(p.exists() for p in ck.values()):
        # Keep the two numbers only. Holding the loaded dicts would keep a second copy of
        # every model's weights on the device for the whole resumed run (3.5 GiB per layer
        # at 131,072 atoms), memory a fresh run does not need.
        sts = {}
        for l in layers:
            st = trainers[l].load_ckpt(ck[l])
            sts[l] = {"step": st["step"], "rows_consumed": st["rows_consumed"]}
            del st
        steps = {st["step"] for st in sts.values()}
        if len(steps) != 1:
            raise RuntimeError(f"layer checkpoints disagree on step {steps}; use --overwrite")
        consumed = sts[layers[0]]["rows_consumed"]
        print(f"  resuming at step {trainers[layers[0]].step}: skipping {consumed:,} rows "
              "(tokenisation only; the shuffle buffer is rebuilt from fresh tokens)")
        for _ in range(consumed):
            next(rows)
    elif resume and any(p.exists() for p in ck.values()):
        raise RuntimeError(f"partial checkpoints in group {layers}; use --overwrite")

    # 3. fill buffers; estimate mu_l, s_l on the first norm_tokens (fresh runs only).
    bufs = {l: ShuffleBuffer(cap, d, dtype=bdtype, seed=cfg.seed + l) for l in layers}

    def refill():
        nonlocal consumed
        while any(b.wants() > 0 for b in bufs.values()):
            a, n = forward(spf)
            consumed += n
            for l in layers:
                bufs[l].add(a[l])

    t0 = time.time()
    refill()
    if trainers[layers[0]].mu is None:
        n_norm = min(int(tcfg.norm_tokens), cap)
        for l in layers:
            mu, s = norm_stats(bufs[l].data[:n_norm])
            trainers[l].set_norm(mu, s)
            print(f"  L{l}: mu/s from first {n_norm:,} train tokens: |mu|={float(mu.norm()):.1f} "
                  f"s={s:.4g}")
    print(f"  buffers full ({cap:,} tokens/layer) in {time.time() - t0:.0f}s")

    # 4. train
    log_every = int(tcfg.log_every)
    ckpt_every = int(tcfg.ckpt_every)
    eval_every = int(getattr(tcfg, "eval_every", 0) or 0)
    logs = {l: open(layer_dir(run_dir, l) / "train_log.jsonl", "a") for l in layers}
    step = trainers[layers[0]].step
    stop = total if max_steps is None else min(total, step + int(max_steps))
    step0, t_loop = step, time.time()           # for s_per_step: this session's steps only
    # memory check (all_dead_from_step): one extra record on the last step before every
    # block is counted as dead, so the log holds the peak without and with AuxK at work
    last_base = (trainers[layers[0]].all_dead_from or 0) - 1
    try:
        while step < stop:
            refill()
            infos = {l: trainers[l].train_step(bufs[l].batch(bs)) for l in layers}
            step += 1
            if step % log_every == 0 or step == stop or step == last_base:
                for l in layers:
                    tr = trainers[l]
                    rec = {"step": step, "tokens": tr.tokens, "lr": tr.sched.get_last_lr()[0],
                           "dead_frac": tr.dead_frac(), "elapsed_s": time.time() - t0,
                           # seconds per step of the loop of this session (Gemma forwards
                           # included, the first buffer fill not), and the process's peak
                           # GPU memory so far
                           "s_per_step": (time.time() - t_loop) / max(1, step - step0),
                           **peaks(), **infos[l]}
                    if tr.all_dead_from is not None:
                        rec["phase"] = "all_dead" if step >= tr.all_dead_from else "base"
                    if eval_every and step % eval_every == 0:
                        rec["heldout"] = evaluate(tr.model, tr.mu, tr.scale,
                                                  holdout[l][:16384], dev, bs)
                    logs[l].write(json.dumps(rec) + "\n")
                    logs[l].flush()
                l = layers[0]
                print(f"  step {step}/{total}  L{l} loss={infos[l]['loss']:.4f} "
                      f"dead={trainers[l].dead_frac():.3f}  {time.time() - t0:.0f}s", flush=True)
            if step % ckpt_every == 0 and step < total:
                for l in layers:
                    trainers[l].save_ckpt(ck[l], {"rows_consumed": consumed, "layer": l})
    finally:
        for f in logs.values():
            f.close()

    if step < total:                                     # --max-steps debug stop
        for l in layers:
            trainers[l].save_ckpt(ck[l], {"rows_consumed": consumed, "layer": l})
        print(f"  stopped at step {step}/{total} (--max-steps); checkpoint saved, not finalised"
              + _peaks_text(peaks()))
        return
    for l in layers:
        ev = evaluate(trainers[l].model, trainers[l].mu, trainers[l].scale, holdout[l], dev, bs)
        e = finalize_layer(trainers[l], run_dir, ev, cfg, run_name, tcfg, tokens_per_layer,
                           manifest_path, consumed, eval_rows, peaks())
        print(f"  L{l} DONE  nMSE={e['nmse']:.4f}  L0={e['l0_blocks']:.2f} blocks  "
              f"dead={e['dead_frac']:.3f}  -> {e['dir']}")
    if gpu_peaks(dev, gemma.device):
        print(f"  group {layers} done." + _peaks_text(peaks()))
    for l in layers:
        trainers[l].model.cpu()
    del trainers
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
