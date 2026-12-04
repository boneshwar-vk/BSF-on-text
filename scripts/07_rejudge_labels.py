#!/usr/bin/env python
"""Re-judge rule-labelled hallucinations with a semantic judge.

WHY THIS EXISTS
---------------
`rule_label` marks a sample factual only on an exact/alias string match. That is
safe in one direction -- an exact match really is correct -- but badly unsafe in
the other. Inspecting the labels showed the "hallucination" class contaminated
with answers that are simply phrased differently:

    gold "Apostle of Ireland"  vs  generated "Saint Patrick"      -> SAME PERSON
    gold "third-most"          vs  generated "3rd"                -> SAME RANK
    gold "the third largest.." vs  generated "Yes"                -> CORRECT
    gold "ship"                vs  generated "Great Lakes freighter" -> CORRECT

Those samples are not hallucinations. The model was right. Including them in the
hallucination class dilutes every internal signal, which is exactly what the
paper's GPT-4o judge -- specified with "numerical tolerance" and "entity
verification" -- was designed to prevent.

Because the contamination is one-directional, only the rule-labelled
hallucinations need re-judging. Factual labels are left untouched.

The judge is a local instruct model (default Qwen2.5-7B-Instruct: ungated, no API
key, no cost). Every verdict is cached to disk by content hash, so reruns are free
and the labelling is frozen and reproducible.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from bsf_text.config import load_config, log_decision, own_output_dir
from bsf_text.seeds import seed_everything
from bsf_text.runtime import preflight
from bsf_text.data.build import read_jsonl, write_jsonl

PROMPT = """You are judging whether a model's answer means the same thing as a reference answer.

Question: {q}
Reference answer: {gold}
Model answer: {gen}

Judge ONLY factual equivalence, not wording. Treat as EQUIVALENT:
- the same entity under a different name ("Saint Patrick" = "Apostle of Ireland")
- the same value in a different format ("3rd" = "third-most", "1989" = "in 1989")
- a correct direct answer to the question, even if phrased unlike the reference
- a more specific but still correct answer ("Great Lakes freighter" for "ship")

Treat as DIFFERENT:
- a different entity, person, place, date, or number
- a contradiction of the reference
- an answer to a different question, or no real answer

Reply with exactly one word: EQUIVALENT or DIFFERENT."""

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--data", required=True)
p.add_argument("--judge", default="Qwen/Qwen2.5-7B-Instruct")
p.add_argument("--limit", type=int, default=None)
p.add_argument("--dry-run", type=int, default=0, help="judge only N samples and print them")
p.add_argument("--rebalance", action="store_true",
               help="also write *_judged_balanced.jsonl: majority class downsampled within each split")
a = p.parse_args()

cfg = load_config(a.config)
seed_everything(cfg.seed)
preflight(cfg.runtime.min_free_gb, 0)

rows = read_jsonl(a.data)
targets = [r for r in rows if r["label"] == 1]          # one-directional: only these
if a.limit:
    targets = targets[:a.limit]
if a.dry_run:
    targets = targets[:a.dry_run]
print(f"{len(rows)} samples, {len(targets)} rule-labelled hallucinations to re-judge")
print("(factual labels come from exact matches and are left untouched)")

cache_dir = cfg.paths.artifacts / "judge_cache"
cache_dir.mkdir(parents=True, exist_ok=True)
key = lambda r: hashlib.sha256(
    json.dumps([r["question"], r["gold"], r["generation"], a.judge], sort_keys=True).encode()
).hexdigest()[:32]

todo = [r for r in targets if not (cache_dir / f"{key(r)}.json").exists()]
print(f"{len(todo)} need the judge; {len(targets)-len(todo)} already cached")

if todo:
    tok = AutoTokenizer.from_pretrained(a.judge)
    judge = AutoModelForCausalLM.from_pretrained(
        a.judge, dtype=torch.bfloat16, device_map={"": 0}).eval()
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    B = 16
    for i in tqdm(range(0, len(todo), B), desc="judging"):
        chunk = todo[i:i + B]
        texts = [tok.apply_chat_template(
            [{"role": "user", "content": PROMPT.format(
                q=r["question"], gold=r["gold"], gen=r["generation"])}],
            tokenize=False, add_generation_prompt=True) for r in chunk]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = judge.generate(**enc, max_new_tokens=4, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for r, o in zip(chunk, out[:, enc["input_ids"].shape[1]:]):
            verdict = tok.decode(o, skip_special_tokens=True).strip().upper()
            equiv = verdict.startswith("EQUIV")
            (cache_dir / f"{key(r)}.json").write_text(
                json.dumps({"verdict": verdict, "equivalent": equiv}))
    del judge
    torch.cuda.empty_cache()

flipped = 0
for r in targets:
    v = json.loads((cache_dir / f"{key(r)}.json").read_text())
    if v["equivalent"]:
        r["label"] = 0                      # was never a hallucination
        r["relabelled"] = True
        flipped += 1

print(f"\n{flipped} of {len(targets)} re-labelled as FACTUAL "
      f"({100*flipped/max(len(targets),1):.1f}% of the hallucination class was contaminated)")

if a.dry_run:
    print("\n--- dry run: sample verdicts ---")
    for r in targets[:20]:
        v = json.loads((cache_dir / f"{key(r)}.json").read_text())
        mark = "FACTUAL " if v["equivalent"] else "HALLUC. "
        print(f"  {mark} gold={r['gold'][:34]!r:38s} gen={r['generation'][:34]!r}")
    print("\nDry run - nothing written. Drop --dry-run to relabel the dataset.")
    raise SystemExit(0)

n_hal = sum(r["label"] for r in rows)
n_fac = len(rows) - n_hal
print(f"class balance is now {n_hal} hallucination / {n_fac} factual")
if not a.rebalance:
    print("NOTE: the set is no longer balanced. Pass --rebalance to also write a balanced")
    print("      dataset, or the probe will see a skewed prior.")

# bsf_text: never write into the ORIGINAL tree (config.own_output_dir).
out_dir = own_output_dir(cfg, a.data)
out = out_dir / (Path(a.data).stem + "_judged.jsonl")
write_jsonl(rows, out)
print(f"wrote {out}")

if a.rebalance:
    # Downsample the majority class WITHIN each split (seeded), so the train/val/test
    # assignment is unchanged and every split is 50/50 as in the paper.
    rng = np.random.default_rng(cfg.seed)
    keep = set()
    for sp in sorted({r["split"] for r in rows}):
        hal = [r["id"] for r in rows if r["split"] == sp and r["label"] == 1]
        fac = [r["id"] for r in rows if r["split"] == sp and r["label"] == 0]
        n = min(len(hal), len(fac))
        for ids in (hal, fac):
            keep.update(rng.choice(ids, n, replace=False).tolist() if ids else [])
        print(f"  {sp}: {len(hal)} hal / {len(fac)} fac -> {n} / {n}")
    bal = [r for r in rows if r["id"] in keep]           # original order preserved
    out_bal = out_dir / (Path(a.data).stem + "_judged_balanced.jsonl")
    write_jsonl(bal, out_bal)
    print(f"wrote {out_bal}  ({len(bal)} samples)")
    # Later stages find activations by data-file stem; ids and generations are
    # unchanged, so point the new stem at the existing cache instead of recomputing.
    acts = cfg.paths.artifacts / "acts"
    src, dst = acts / Path(a.data).stem, acts / out_bal.stem
    if src.is_dir() and not dst.exists():
        dst.symlink_to(src.resolve(), target_is_directory=True)
        print(f"linked {dst} -> {src}")
    log_decision("labels", f"rebalanced re-judged set within each split: {len(bal)} samples")
log_decision("labels", f"semantic re-judge via {a.judge}: {flipped}/{len(targets)} "
                       f"rule-labelled hallucinations were actually correct")
