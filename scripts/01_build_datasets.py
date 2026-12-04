#!/usr/bin/env python
"""GATE 3. Generate with Gemma, label, balance, split. This is the long GPU pass."""
import argparse, json
from pathlib import Path
from tqdm import tqdm

from bsf_text.config import load_config, log_decision
from bsf_text.seeds import seed_everything
from bsf_text.runtime import preflight
from bsf_text.model import load_gemma, build_prompt
from bsf_text.data.build import (load_halueval, load_triviaqa, rule_label,
                                 first_line, balance, split_rows, write_jsonl)

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--dataset", choices=["halueval", "triviaqa"], required=True)
p.add_argument("--halueval-path", default="artifacts/raw/qa_data.json")
p.add_argument("--limit", type=int, default=None)
p.add_argument("--smoke", action="store_true")
a = p.parse_args()

cfg = load_config(a.config)
seed_everything(cfg.seed)
preflight(cfg.runtime.min_free_gb, 0)

dcfg = getattr(cfg.data, a.dataset)
pool = a.limit or (32 if a.smoke else dcfg.oversample_pool)
n_total = 32 if a.smoke else dcfg.n_total

rows = (load_halueval(Path(a.halueval_path), pool) if a.dataset == "halueval"
        else load_triviaqa(pool))
print(f"loaded {len(rows)} raw {a.dataset} items")

g = load_gemma(cfg)
B = cfg.runtime.batch_size
out = []
for i in tqdm(range(0, len(rows), B), desc="generating"):
    chunk = rows[i:i + B]
    prompts = [build_prompt(r["question"],
                            r["knowledge"] if a.dataset == "halueval" else None,
                            cfg.model.n_shot) for r in chunk]
    gens = g.generate(prompts, cfg.model.max_new_tokens)
    for r, prompt, gen in zip(chunk, prompts, gens):
        lab = rule_label(gen, r["gold"], r["aliases"])
        if lab is None:
            continue
        out.append({**r, "prompt": prompt, "generation": first_line(gen), "label": lab})

n_amb = len(rows) - len(out)
print(f"labelled {len(out)}  (dropped {n_amb} ambiguous = {100*n_amb/len(rows):.1f}%)")
print(f"  hallucination={sum(r['label'] for r in out)}  factual={sum(1-r['label'] for r in out)}")

final = balance(out, n_total, cfg.seed)
if a.dataset == "halueval":
    final = split_rows(final, (cfg.data.split.train, cfg.data.split.val, cfg.data.split.test), cfg.seed)
else:
    for r in final:
        r["split"] = "ood_test"        # OOD is TEST ONLY. Never fit anything on it.

path = cfg.paths.artifacts / f"{a.dataset}_{n_total}.jsonl"
write_jsonl(final, path)
qw = sum(len(r["question"].split()) for r in final) / len(final)
aw = sum(len(r["generation"].split()) for r in final) / len(final)
print(f"wrote {path}  n={len(final)}  avg_question_words={qw:.1f}  avg_answer_words={aw:.1f}")
log_decision("split", f"{a.dataset}: 70/15/15 split; ambiguity drop rate {100*n_amb/len(rows):.1f}%")
log_decision("labels", "Labelled Gemma's OWN greedy generation, not the dataset's canned answer")
