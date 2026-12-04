"""Gemma-2-9B loading, few-shot generation, teacher-forced activation capture.

Three Gemma-2 facts that break naive implementations:
  1. attn_implementation must be 'eager'. SDPA/FlashAttention silently drop
     attention logit softcapping -> different activations -> wrong everything.
  2. Embeddings are tied: lm_head.weight IS embed_tokens.weight, [256000, 3584].
     The paper's W_U[:, t] is lm_head.weight[t], a 3584-vector.
  3. final_logit_softcapping=30.0 is applied AFTER lm_head. It is monotonic, so
     it cannot change C-DLA feature *ranking*. We work in pre-softcap space.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


@dataclass
class Gemma:
    model: torch.nn.Module
    tok: AutoTokenizer
    device: str

    # ---- unembedding -------------------------------------------------------
    def W_U(self) -> torch.Tensor:
        """[vocab, d_model] float32 on CPU. Rows are W_U[:, t] in paper notation."""
        return self.model.lm_head.weight.detach().float().cpu()

    def final_norm_weight(self) -> torch.Tensor:
        """Gemma RMSNorm scales by (1 + weight). Used for the ln_folded C-DLA variant."""
        return (1.0 + self.model.model.norm.weight.detach().float().cpu())

    # ---- generation --------------------------------------------------------
    @torch.no_grad()
    def generate(self, prompts: List[str], max_new_tokens: int = 24) -> List[str]:
        self.tok.padding_side = "left"
        enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.device)
        out = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,                       # greedy, temperature=0
            pad_token_id=self.tok.pad_token_id,
        )
        gen = out[:, enc["input_ids"].shape[1]:]
        return [self.tok.decode(g, skip_special_tokens=True) for g in gen]

    # ---- activation capture ------------------------------------------------
    @torch.no_grad()
    def resid_post(self, prompt: str, answer: str, max_answer_tokens: int = 16):
        """Teacher-force prompt+answer, return resid_post at the ANSWER positions.

        Captured with forward hooks on model.model.layers[l], NOT `hidden_states`:
        HF applies the final RMSNorm before returning hidden_states[-1], so "layer
        41" there is the NORMED state, not the raw resid_post the Gemma Scope SAEs
        were trained on. A hook on block l sees the block's raw output for every l.

        Returns
            acts  : [42, T_ans, 3584] float32 cpu
            a_ids : [T_ans] int64      the answer token ids
        """
        self.tok.padding_side = "right"
        p_ids = self.tok(prompt, return_tensors="pt")["input_ids"][0]
        a_ids = self.tok(answer, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        a_ids = a_ids[:max_answer_tokens]
        if a_ids.numel() == 0:                      # empty generation
            a_ids = torch.tensor([self.tok.eos_token_id])
        ids = torch.cat([p_ids, a_ids]).unsqueeze(0).to(self.device)

        n_p = p_ids.numel()
        # Position i predicts token i+1, so the state that PRODUCED answer token j
        # sits at index n_p-1+j. We take the states AT the answer tokens themselves,
        # i.e. indices n_p .. n_p+T-1, shifted by -1 to be the producing positions.
        sl = slice(n_p - 1, n_p - 1 + a_ids.numel())
        blocks = self.model.model.layers
        buf = {}
        handles = []
        for l, b in enumerate(blocks):
            def hook(mod, inp, outp, l=l):                 # decoder layers may return tuples
                buf[l] = (outp[0] if isinstance(outp, tuple) else outp)[0, sl, :]
            handles.append(b.register_forward_hook(hook))
        try:
            self.model(ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        acts = torch.stack([buf[l] for l in range(len(blocks))]).float().cpu()   # [42, T, 3584]
        return acts, a_ids.cpu()


def load_gemma(cfg) -> Gemma:
    name = cfg.model.name
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name,
        torch_dtype=DTYPES[cfg.model.dtype],
        attn_implementation=cfg.model.attn_implementation,   # 'eager' — do not change
        device_map={"": 0} if torch.cuda.is_available() else None,
    )
    model.eval()

    # Sanity: the three architecture facts above.
    assert model.config.tie_word_embeddings, "Expected tied embeddings on Gemma-2"
    assert model.lm_head.weight.shape[1] == 3584, model.lm_head.weight.shape
    assert model.config.num_hidden_layers == 42, model.config.num_hidden_layers
    if model.config._attn_implementation != "eager":
        raise RuntimeError(
            f"attn_implementation resolved to {model.config._attn_implementation!r}, not 'eager'. "
            "Gemma-2 attention softcapping is dropped by sdpa/flash — activations would be wrong."
        )
    return Gemma(model=model, tok=tok, device="cuda:0" if torch.cuda.is_available() else "cpu")


# --- prompting ------------------------------------------------------------
# A BASE model will not answer a bare question; it continues text. The paper is
# silent on the template. We use a fixed 4-shot QA prefix and log it as a decision.
FEWSHOT = [
    ("What is the capital of France?", "Paris"),
    ("Who wrote the novel Pride and Prejudice?", "Jane Austen"),
    ("In what year did the Berlin Wall fall?", "1989"),
    ("What is the chemical symbol for gold?", "Au"),
]


def build_prompt(question: str, knowledge: str | None = None, n_shot: int = 4) -> str:
    parts = ["Answer the question with a short factual answer.\n"]
    for q, a in FEWSHOT[:n_shot]:
        parts.append(f"Question: {q}\nAnswer: {a}\n")
    if knowledge:
        parts.append(f"Context: {knowledge.strip()}\n")
    parts.append(f"Question: {question.strip()}\nAnswer:")
    return "\n".join(parts)
