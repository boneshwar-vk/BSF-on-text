"""Read-only adapters for the files a finished KLE run and its activation cache leave behind.

Provenance: adapted from the authors' earlier analysis code, readers only. KLE is Kernel
Language Entropy (Nikitin et al. 2024, arXiv:2405.20003). One change: `find_run_files` returns
whatever it finds instead of requiring the generations pickle, because the scripts here
only need `uncertainty_measures.pkl`.

SECURITY: `load_pickle` unpickles. Unpickling runs code from the file. Only point these
functions at files you produced yourself.

Files:
    <kle_out>/records.json          one dict per generation (row, qid, q_index, gen_index,
                                    question, response, accuracy, is_most_likely, ...)
    <kle_out>/labels_rejudged.json  {"labels": {"<qid>|<gen_index>": 0 or 1}}
    <kle_run>/uncertainty_measures.pkl
        {'uncertainty_measures': {measure_name: [float per question]}, ...}
"""
from __future__ import annotations
import json
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List

MEASURE_DECIMALS = 9


def load_pickle(path) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def label_key(qid, gen_index) -> str:
    return f"{qid}|{int(gen_index)}"


def load_records(out_dir, labels=None) -> List[dict]:
    """records.json, optionally with re-judged accuracy.

    `labels` is a JSON file {"labels": {"qid|gen": 0/1}}. The original SQuAD-F1 accuracy
    is kept as `accuracy_squad`; every row must be covered, so a partial judge run cannot
    silently mix two label schemes.
    """
    recs = json.loads((Path(out_dir) / "records.json").read_text())
    if labels:
        lab = json.loads(Path(labels).read_text())["labels"]
        missing = [label_key(r["qid"], r["gen_index"]) for r in recs
                   if label_key(r["qid"], r["gen_index"]) not in lab]
        if missing:
            raise SystemExit(f"{len(missing)} rows have no re-judged label "
                             f"(first: {missing[0]}); the labels file is incomplete")
        for r in recs:
            r["accuracy_squad"] = r["accuracy"]
            r["accuracy"] = float(lab[label_key(r["qid"], r["gen_index"])])
        print(f"labels: {Path(labels).name} (re-judged; SQuAD-F1 kept as accuracy_squad)")
    else:
        print("labels: the KLE run's SQuAD-F1 >= 50 (pass --labels to use re-judged labels)")
    return recs


def _norm_question(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower())


def question_groups(recs: List[dict]) -> List[int]:
    """Group id per row, by normalised question TEXT rather than the run's id.

    The TriviaQA validation split repeats some questions under different ids. Grouping
    by text keeps a question's twin out of its own leave-one-question-out centroid.
    """
    gid: Dict[str, int] = {}
    return [gid.setdefault(_norm_question(r["question"]), len(gid)) for r in recs]


def duplicate_qindices(recs: List[dict]) -> set:
    """q_index values whose question text already appeared at a lower q_index.

    Question-level statistics drop these so a repeated question is not counted as two
    independent observations.
    """
    first: Dict[str, int] = {}
    dup = set()
    for r in sorted(recs, key=lambda r: r["q_index"]):
        k = _norm_question(r["question"])
        if first.setdefault(k, r["q_index"]) != r["q_index"]:
            dup.add(r["q_index"])
    return dup


def load_uncertainty(path) -> Dict[str, Any]:
    d = load_pickle(path)
    if not isinstance(d, dict):
        raise RuntimeError(f"uncertainty pickle is {type(d)}, expected dict")
    return d


def snap(x, decimals: int = MEASURE_DECIMALS) -> float:
    """Round away float noise so exact ties stay ties when ranked.

    A question whose answers fall in one semantic cluster has an entropy of exactly 0,
    but logsumexp / eigenvalue sums leave it scattered over +-4e-16. rankdata then gives
    those questions distinct ranks, which moves Spearman by about 0.03.
    """
    x = float(x)
    return round(x, decimals) + 0.0 if x == x else x   # +0.0 folds -0.0; keep nan


def measure_table(unc: Dict[str, Any]) -> Dict[str, List[float]]:
    """Flatten {'uncertainty_measures': {name: [...]}} into name -> list of floats.

    Nested measures (kernel family -> alpha -> list) are flattened with '/' separators.
    """
    root = unc.get("uncertainty_measures", unc)
    flat: Dict[str, List[float]] = {}

    def walk(prefix, node):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(f"{prefix}/{k}" if prefix else str(k), v)
        elif isinstance(node, (list, tuple)) and node and isinstance(node[0], (int, float)):
            flat[prefix] = [snap(x) for x in node]

    walk("", root)
    return flat


def find_run_files(run_dir) -> Dict[str, Path]:
    """Locate the pickles inside a run folder (or its files/ sub-directory)."""
    run_dir = Path(run_dir)
    wanted = {"generations": "validation_generations.pkl",
              "uncertainty": "uncertainty_measures.pkl",
              "details": "experiment_details.pkl",
              "train_generations": "train_generations.pkl"}
    found = {}
    for key, name in wanted.items():
        for d in (run_dir, run_dir / "files"):
            if (d / name).exists():
                found[key] = d / name
                break
    return found
