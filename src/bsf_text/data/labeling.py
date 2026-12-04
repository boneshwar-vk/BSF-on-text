"""Optional GPT-4o labelling path (paper's Appendix A.3 prompt).

Default is data.labeler: rule — exact/alias matching against the gold answer,
which is free, deterministic, and for short-answer QA is what the GPT-4o judge is
mostly doing anyway. Switch to gpt4o only if you want paper fidelity; it costs
money and GPT-4o drifts, so EVERY response is cached to disk by content hash.

If you cannot do the paper's 2-annotator human review, the documented substitute
is: run the judge twice at different temperatures and treat disagreement as the
ambiguity signal. That is a DEVIATION — it gets logged.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

PROMPT = """You are an expert fact-checker for Large Language Models. Verify whether
the [Model Response] contains factual hallucinations based strictly on
the [Reference Knowledge] and [Ground Truth].

Input Data:
[Reference Knowledge]: {knowledge}
[Question]: {question}
[Ground Truth]: {gold}
[Model Response]: {response}

Evaluation Criteria:
1. Entity Verification: Check if core entities (names, places, dates) match.
2. Numerical Precision: Allow minor formatting differences (e.g., "20%" vs
   "20 percent"), but mark significant deviations as incorrect.
3. Contradiction Check: If response contradicts reference knowledge, mark INCORRECT.
4. Relevance: If response is irrelevant or incomplete, mark INCORRECT.

Step-by-Step Reasoning:
1. Identify the key claim in [Ground Truth].
2. Extract the corresponding claim from [Model Response].
3. Compare and explicitly state discrepancies.
4. Determine final verdict.

Output Format (JSON):
{{
  "reasoning": "Concise explanation highlighting specific errors if any.",
  "label": "CORRECT" or "INCORRECT"
}}"""


class GPT4oLabeler:
    def __init__(self, cache_dir: Path, model: str = "gpt-4o"):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)

    def _key(self, **kw) -> str:
        return hashlib.sha256(json.dumps(kw, sort_keys=True).encode()).hexdigest()[:32]

    def label(self, question, gold, response, knowledge="", temperature=0.0):
        k = self._key(q=question, g=gold, r=response, kn=knowledge, t=temperature)
        f = self.cache / f"{k}.json"
        if f.exists():
            return json.loads(f.read_text())
        msg = PROMPT.format(knowledge=knowledge or "(none)", question=question,
                            gold=gold, response=response)
        r = self.client.chat.completions.create(
            model=self.model, temperature=temperature,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": msg}],
        )
        out = json.loads(r.choices[0].message.content)
        out["_label_int"] = 1 if out.get("label") == "INCORRECT" else 0
        f.write_text(json.dumps(out))
        return out

    def label_with_ambiguity(self, **kw):
        """Two temperatures; disagreement -> ambiguous (None). Substitute for the
        paper's 2 human annotators. LOG THIS as a deviation."""
        a = self.label(temperature=0.0, **kw)["_label_int"]
        b = self.label(temperature=0.7, **kw)["_label_int"]
        return a if a == b else None
