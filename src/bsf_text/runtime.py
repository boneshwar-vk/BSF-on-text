"""Shared-server guards. A noisy neighbour must never kill a long run silently."""
from __future__ import annotations
import os
import torch


GIB = 2 ** 30          # all memory figures are GiB: what nvidia-smi shows as MiB / 1024


def is_auto(min_free_gb) -> bool:
    return min_free_gb is None or str(min_free_gb).strip().lower() == "auto"


def device_index(device) -> int:
    """'cuda:1' -> 1, 'cuda' -> 0, 1 -> 1."""
    if isinstance(device, int):
        return device
    d = torch.device(device)
    if d.type != "cuda":
        raise ValueError(f"not a GPU device: {device!r}")
    return 0 if d.index is None else int(d.index)


def preflight(min_free_gb=22.0, device: int = 0, estimate: dict | None = None,
              mem_info=None, train_device=None) -> float:
    """Abort BEFORE loading weights if the card is contended. Figures are in GiB (bytes /
    2**30, what nvidia-smi shows as MiB / 1024); the name of the setting is older.

    min_free_gb: a number refuses below that many GiB free on `device` (the old rule).
    "auto" needs `estimate` (memory.train_estimate) and applies memory.verdict: refuse
    only if Gemma and the parameters cannot fit, otherwise warn. If the estimate is for a
    trainer on its own card (`separate_device`, --train-device), `train_device` names that
    card: Gemma's need is checked on `device`, the trainer's on `train_device`.
    `mem_info(device) -> (free, total)` in bytes replaces torch.cuda.mem_get_info (tests).

    NOTE: `device` is the index AFTER CUDA_VISIBLE_DEVICES remapping, so if you
    `export CUDA_VISIBLE_DEVICES=2`, the only visible device is index 0.
    """
    auto = is_auto(min_free_gb)
    split = bool(auto and estimate is not None and estimate.get("separate_device"))
    tdev = device_index(train_device) if split and train_device is not None else device
    if mem_info is None:
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA device visible. Check CUDA_VISIBLE_DEVICES and your driver.")
        n = torch.cuda.device_count()
        for dv in sorted({device, tdev}):
            if dv >= n:
                raise RuntimeError(
                    f"Requested device {dv} but only {n} visible. "
                    f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','<unset>')}; "
                    f"indices are remapped to 0..{n-1}."
                )
        mem_info = torch.cuda.mem_get_info
    free, total = mem_info(device)
    free_gib, total_gib = free / GIB, total / GIB
    if auto:
        if estimate is None:
            raise ValueError("min_free_gb=auto needs a memory estimate")
        from .memory import MARGIN_GIB, verdict
        if split:                                   # Gemma alone on `device`
            need = estimate["gemma_dev_gib"]
            if free_gib < need:
                raise RuntimeError(f"GPU{device}: only {free_gib:.1f} GiB free; Gemma needs about "
                                   f"{need:.1f} GiB there. A neighbour is using it, or the card "
                                   "is too small.")
            print(f"[preflight] GPU{device} (Gemma): {free_gib:.1f}/{total_gib:.1f} GiB free, "
                  f"estimate {need:.1f} GiB — " + ("OK." if free_gib >= need + MARGIN_GIB else
                                                  "WARNING. Less than "
                                                  f"{MARGIN_GIB:g} GiB to spare."))
            tfree, ttotal = (x / GIB for x in mem_info(tdev))
        else:
            tfree, ttotal = free_gib, total_gib
        kind, msg = verdict(estimate, tfree)
        if kind == "refuse":
            raise RuntimeError(f"GPU{tdev}: {msg}")
        print(f"[preflight] GPU{tdev}{' (trainer)' if split else ''}: {tfree:.1f}/{ttotal:.1f} "
              "GiB free — " + ("OK. " if kind == "ok" else "WARNING. ") + msg)
        return free_gib
    min_free_gb = float(min_free_gb)
    if free_gib < min_free_gb:
        raise RuntimeError(
            f"GPU{device}: only {free_gib:.1f} GiB free of {total_gib:.1f} (need {min_free_gb}). "
            f"A neighbour is using it. Wait, or pick a quieter card with CUDA_VISIBLE_DEVICES."
        )
    print(f"[preflight] GPU{device}: {free_gib:.1f}/{total_gib:.1f} GiB free — OK")
    return free_gib


def card_gib(device) -> float | None:
    """Total memory of the card behind `device` in GiB; None for a CPU device."""
    try:
        idx = device_index(device)
    except ValueError:
        return None
    if not torch.cuda.is_available() or idx >= torch.cuda.device_count():
        return None
    return torch.cuda.mem_get_info(idx)[1] / GIB


def device_str(cfg) -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"
