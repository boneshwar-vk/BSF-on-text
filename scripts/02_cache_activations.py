#!/usr/bin/env python
"""Cache resid_post for every sample, then RELEASE THE MODEL.

This is the single most important shared-server habit: never hold Gemma and the
SAEs resident at once. Peak per-GPU footprint stays low and predictable, and a
neighbour's spike cannot OOM-kill you mid-run.

Storage: 42 layers x T tokens x 3584 x 2 bytes (fp16). At T=16 that is ~4.8 MB
per sample -> ~28 GB for 5,800 samples. Check `df -h` before you start.

bsf_text: normally SKIPPED. The cache does not depend on the SAE/BSF, so
config.acts_dir() reads the original hallusae cache (reuse.acts). Run this only for
a fresh run; it always writes to bsf_text/artifacts/acts/<stem>, never to the
original tree.
"""
import argparse
import numpy as np
from tqdm import tqdm

from bsf_text.config import load_config
from bsf_text.seeds import seed_everything
from bsf_text.runtime import preflight
from bsf_text.model import load_gemma
from bsf_text.data.build import read_jsonl

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--data", required=True, help="path to *.jsonl from step 01")
p.add_argument("--limit", type=int, default=None)
a = p.parse_args()

cfg = load_config(a.config)
seed_everything(cfg.seed)
preflight(cfg.runtime.min_free_gb, 0)

rows = read_jsonl(a.data)
if a.limit:
    rows = rows[:a.limit]
outdir = cfg.paths.artifacts / "acts" / a.data.split("/")[-1].replace(".jsonl", "")
outdir.mkdir(parents=True, exist_ok=True)

todo = [r for r in rows if not (outdir / f"{r['id']}.npz").exists()] if cfg.runtime.resume else rows
print(f"{len(rows)} samples, {len(todo)} to compute (resume={cfg.runtime.resume})")

if todo:
    g = load_gemma(cfg)
    tok = g.tok
    for r in tqdm(todo, desc="caching"):
        acts, gen_ids = g.resid_post(r["prompt"], " " + r["generation"],
                                     cfg.activations.max_answer_tokens)
        gold_ids = tok(" " + r["gold"], return_tensors="pt",
                       add_special_tokens=False)["input_ids"][0]
        np.savez_compressed(
            outdir / f"{r['id']}.npz",
            acts=acts.numpy().astype(cfg.activations.store_dtype),   # [42, T, 3584]
            gen_ids=gen_ids.numpy(),
            gold_ids=gold_ids.numpy(),
            label=np.int64(r["label"]),
        )
    del g
    import torch; torch.cuda.empty_cache()

print(f"done -> {outdir}")
print("MODEL RELEASED. Every later stage reads from disk; Gemma is never loaded again.")
