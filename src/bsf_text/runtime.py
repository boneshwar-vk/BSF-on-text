"""Shared-server guards. A noisy neighbour must never kill a long run silently."""
from __future__ import annotations
import os
import torch


def preflight(min_free_gb: float = 22.0, device: int = 0) -> float:
    """Abort BEFORE loading weights if the card is contended.

    NOTE: `device` is the index AFTER CUDA_VISIBLE_DEVICES remapping, so if you
    `export CUDA_VISIBLE_DEVICES=2`, the only visible device is index 0.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device visible. Check CUDA_VISIBLE_DEVICES and your driver.")
    n = torch.cuda.device_count()
    if device >= n:
        raise RuntimeError(
            f"Requested device {device} but only {n} visible. "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','<unset>')}; "
            f"indices are remapped to 0..{n-1}."
        )
    free, total = torch.cuda.mem_get_info(device)
    free_gb, total_gb = free / 1e9, total / 1e9
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"GPU{device}: only {free_gb:.1f} GB free of {total_gb:.1f} (need {min_free_gb}). "
            f"A neighbour is using it. Wait, or pick a quieter card with CUDA_VISIBLE_DEVICES."
        )
    print(f"[preflight] GPU{device}: {free_gb:.1f}/{total_gb:.1f} GB free — OK")
    return free_gb


def device_str(cfg) -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"
